"""Propagate a pupil field with the angular Fresnel approximation.

The pupil acquires a quadratic phase. Its Fourier transform gives the angular
amplitude. Use the screen coordinates and the spherical phase to recover a
complex field on a flat detector, or convolve the angular intensity kernel
with the radiance of an extended source.

References
----------
D. G. Voelz, Computational Fourier Optics: A MATLAB Tutorial, SPIE (2011),
doi:10.1117/3.858456.
Y. Hu et al., "Efficient full-path optical calculation of scalar and vector
diffraction using the Bluestein method," Light: Science & Applications 9,
119 (2020), doi:10.1038/s41377-020-00362-z.
R. de la Fuente Herrezuelo, Efficient convolution-based nonparaxial
propagation of partially coherent light, arXiv:2611.27232 (2026).
"""
import numpy as np
from ..util import backend_functions
from ..util.bluestein_FFT import bluestein_fft2


# Samples per Fourier fringe for local cubic interpolation. This controls the
# internal spectrum only; it does not change the requested Cartesian monitor.
_OVERSAMPLING = 8


def angular_fresnel_method(field, z, x_interval, y_interval, Nx_mon=None, Ny_mon=None):
    """Evaluate angular Fresnel propagation on a rectangular monitor.
    
    Parameters
    ----------
    field: input MonochromaticField, including its pupil samples and wavelength.
    z: positive propagation distance, in micrometres.
    x_interval: first and last horizontal monitor coordinates, in micrometres.
    y_interval: first and last vertical monitor coordinates, in micrometres.
    Nx_mon: horizontal monitor count, at least 2; None uses field.Nx.
    Ny_mon: vertical monitor count, at least 2; None uses field.Ny.
    
    Returns
    -------
    x, y: endpoint-inclusive horizontal and vertical monitor axes, in micrometres.
    E: complex propagated field with shape (len(y), len(x)).
    
    Notes
    -----
    Let E_0(ξ, η) be the complex input field, including the pupil
    transmission and any earlier optics. It is zero outside the input pupil.
    With wavelength λ and positive distance z, the propagation model is

        E_AF(x, y; z) =
            z / (i*λ*(z^2 + x^2 + y^2))
            * exp(2*π*i*sqrt(z^2 + x^2 + y^2)/λ)
            * integral(ξ=-inf..inf) integral(η=-inf..inf) [
                E_0(ξ, η)
                * exp(i*π*(ξ^2 + η^2)/(λ*z))
                * exp(-2*π*i*(x*ξ + y*η)
                      /(λ*sqrt(z^2 + x^2 + y^2)))
              ] dη dξ
    
    Here (ξ, η) are coordinates in the input plane and (x, y) are
    coordinates on the monitor. All lengths use the same units. The first
    exponential is the spherical phase factor; the second is the quadratic
    Fresnel phase in the pupil; the third evaluates its Fourier transform
    at direction cosines x/sqrt(z^2+x^2+y^2) and y/sqrt(z^2+x^2+y^2).

    The code first applies the quadratic phase to form Q, then takes its
    Fourier transform and divides by λ to get the angular amplitude A.
    To recover E at a monitor point, it uses the distance from the pupil
    origin, ρ = sqrt(z² + x² + y²), and the direction (x/ρ, y/ρ).

        Q(ξ, η) = E₀(ξ, η) exp[iπ(ξ² + η²)/(λz)]
        A(α, β) = (1/λ) ∫∫ Q(ξ, η) exp[−2πi(αξ + βη)/λ] dξ dη
        E(x, y) = z exp(2πiρ/λ) A(x/ρ, y/ρ) / (iρ²)

    Numerically, FFT/Bluestein transforms (or the supplied pupil quadrature)
    evaluate the pupil transform. Cubic interpolation samples it at the
    required directions. The factors outside the integral are then applied
    directly. The monitor must resolve phase before further propagation.

    References
    ----------
    R. de la Fuente Herrezuelo, Efficient convolution-based nonparaxial
    propagation of partially coherent light (2026), accompanying manuscript.
    """
    bd = backend_functions.backend
    _check_distance(z)
    nx = field.Nx if Nx_mon is None else Nx_mon
    ny = field.Ny if Ny_mon is None else Ny_mon
    if any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 2
           for n in (nx, ny, field.Nx, field.Ny)):
        raise ValueError("Input and monitor counts must be integers >= 2.")
    for interval in (x_interval, y_interval):
        if len(interval) != 2:
            raise ValueError("Use two endpoints for each output interval.")
        if not _traced(*interval) and (not np.isfinite(interval).all() or interval[1] <= interval[0]):
            raise ValueError("Output intervals must be finite and increasing.")
    bounds = ((-1., 1.), (-1., 1.))
    if not _traced(z, *x_interval, *y_interval):
        # Extrema occur at the edges or at the closest point to either axis.
        xx, yy = np.meshgrid([*x_interval, np.clip(0, *x_interval)],
                             [*y_interval, np.clip(0, *y_interval)])
        rho = np.sqrt(float(z)**2+xx*xx+yy*yy)
        bounds = ((float((xx/rho).min()), float((xx/rho).max())),
                  (float((yy/rho).min()), float((yy/rho).max())))

    x, y = bd.linspace(*x_interval, nx), bd.linspace(*y_interval, ny)
    xx, yy = bd.meshgrid(x, y)
    rho = bd.sqrt(z*z+xx*xx+yy*yy)
    # Chirp the pupil, then transform it at the monitor directions (x/rho, y/rho).
    amplitude = field.E * bd.exp(1j*bd.pi*(field.xx**2 + field.yy**2)/(field.λ*z))
    amplitude = _sample_amplitude(field, amplitude, xx/rho, yy/rho, bounds)
    E = z/(1j*rho**2) * bd.exp(2j*bd.pi*rho/field.λ) * amplitude
    return x, y, E


def angular_fresnel_response(field, z, samples=1024, limit=2.0):
    """Compute the intensity kernel on a uniform grid of direction cosines.

    Use this grid to convolve the pupil response with an extended source.
    Inside α² + β² < 1, the kernel is the squared magnitude of the chirped
    pupil transform divided by λ². Shifting the response during convolution
    also needs values outside that disk. There we use the unchirped pupil
    transform with the same normalization.

    Parameters
    ----------
    field : MonochromaticField
        Input pupil field.
    z : float
        Positive, finite propagation distance in micrometres.
    samples : int, optional
        Number of samples per angular axis, at least eight.
    limit : float, optional
        Half-width of the angular grid. Use at least two to cover source shifts.

    Returns
    -------
    a, K : arrays
        Both axes use the same coordinates ``a``. The entry ``K[j, i]`` is the
        angular kernel at (a[i], a[j]), before conversion to screen irradiance.
    """
    _check_distance(z)
    if isinstance(samples, (bool, np.bool_)) or not isinstance(samples, (int, np.integer)) or samples < 8:
        raise ValueError("Use integer angular_samples >= 8.")
    if not np.isfinite(limit) or limit < 2:
        raise ValueError("Use angular_limit >= 2.")
    bd = backend_functions.backend
    a = (bd.arange(samples)-samples//2)*(2*limit/samples)
    A = field.E * bd.exp(1j*bd.pi*(field.xx**2 + field.yy**2)/(field.λ*z))
    A = _fourier_amplitude(field, A, a, a)
    B = _fourier_amplitude(field, field.E, a, a)
    inside = a[None, :]**2+a[:, None]**2 < 1
    return a, bd.where(inside, bd.abs(A)**2, bd.abs(B)**2)


def angular_fresnel_response_at(field, z, alpha, beta):
    """Evaluate the angular intensity kernel at selected direction pairs.

    Use this when only part of the angular response contributes to the monitor.
    The normalization and the continuation outside the unit disk are the same
    as in ``angular_fresnel_response``. A regular NumPy mesh can be transformed
    directly. For irregular directions we interpolate the complex amplitude
    before taking its squared magnitude.

    Parameters
    ----------
    field : MonochromaticField
        Input pupil field.
    z : float
        Positive, finite propagation distance in micrometres.
    alpha, beta : array-like
        Direction cosines. Two vectors of equal length select matching pairs.
        Use a row and a column to request all combinations of two axes.

    Returns
    -------
    K : array or scalar
        Angular kernel with the broadcast shape of ``alpha`` and ``beta``.
    """
    _check_distance(z)
    bd = backend_functions.backend
    # On a row-major angular mesh, beta first changes at the start of row two.
    # Check the candidate axes before using them for a direct Fourier transform.
    axes = None
    if isinstance(alpha, np.ndarray) and isinstance(beta, np.ndarray):
        paired_alpha, paired_beta = np.broadcast_arrays(alpha, beta)
        row_width = int(np.argmax(paired_beta != paired_beta.flat[0])) if paired_beta.size else 0
        if row_width >= 2 and paired_beta.size % row_width == 0:
            alpha_rows = paired_alpha.reshape(-1, row_width)
            beta_rows = paired_beta.reshape(-1, row_width)
            a, b = alpha_rows[0], beta_rows[:, 0]
            da, db = np.diff(a), np.diff(b)
            if (np.all(alpha_rows == a) and np.all(beta_rows == b[:, None])
                    and np.all(a[1:] > a[:-1]) and np.all(b[1:] > b[:-1])
                    and np.allclose(da, da[0], rtol=1e-9, atol=1e-15)
                    and np.allclose(db, db[0], rtol=1e-9, atol=1e-15)):
                axes = a, b

    if axes is None:
        a, b = bd.broadcast_arrays(bd.asarray(alpha), bd.asarray(beta))
        inside = a*a + b*b < 1
        all_inside = not _traced(inside) and bool(bd.all(inside))
        transform = _sample_amplitude
    else:
        a, b = axes
        inside = a[None, :]**2 + b[:, None]**2 < 1
        all_inside = np.all(inside)
        a, b = bd.asarray(a), bd.asarray(b)
        transform = _fourier_amplitude

    # The unchirped continuation is needed only if a direction can leave the unit disk.
    A = field.E * bd.exp(1j*bd.pi*(field.xx**2 + field.yy**2)/(field.λ*z))
    A = transform(field, A, a, b)
    K = bd.abs(A)**2
    if not all_inside:
        B = transform(field, field.E, a, b)
        K = bd.where(bd.asarray(inside), K, bd.abs(B)**2)
    return K if axes is None else K.reshape(paired_alpha.shape)


def _fourier_amplitude(field, values, a, b, center=(0, 0)):
    """Transform the pupil onto two uniform angular axes and divide by wavelength.

    Use the supplied integration weights for a physical-pixel pupil and a
    Bluestein transform for a regular pupil. ``center`` sets the phase origin
    so that a shifted pupil can be interpolated accurately.
    """
    bd = backend_functions.backend
    if hasattr(field, "pupil_quadrature"):
        A = field.pupil_quadrature.fourier_transform(values, a/field.λ, b/field.λ)/field.λ
        return A*bd.exp(2j*bd.pi*(center[0]*a[None, :]+center[1]*b[:, None])/field.λ)
    A = bluestein_fft2(values, a[0]/field.λ, a[-1]/field.λ, 1/field.dx,
                      b[0]/field.λ, b[-1]/field.λ, 1/field.dy, Nx=len(a), Ny=len(b))
    A *= field.dx*field.dy/field.λ
    A *= bd.exp(-2j*bd.pi*(field.x[0]-center[0])*a/field.λ)[None, :]
    A *= bd.exp(-2j*bd.pi*(field.y[0]-center[1])*b/field.λ)[:, None]
    return A


def _sample_amplitude(field, values, alpha, beta, bounds=None):
    """Sample the pupil transform at paired directions by cubic interpolation.

    For a small region, evaluate just the angular window that contains it.
    A padded FFT covers wider regions and keeps the array sizes fixed when
    JAX traces the input geometry. Both paths interpolate the complex
    amplitude about the pupil centre, then restore its translation phase.
    Keep physical-pixel quadrature geometry fixed when using JAX JIT.
    """
    bd = backend_functions.backend
    alpha, beta = bd.broadcast_arrays(bd.asarray(alpha), bd.asarray(beta))
    center = (field.x[field.Nx//2], field.y[field.Ny//2])
    quadrature = hasattr(field, "pupil_quadrature")
    if bounds is None and not _traced(alpha, beta):
        bounds = ((float(alpha.min()), float(alpha.max())),
                  (float(beta.min()), float(beta.max())))
    if bounds is None and quadrature:
        # Eq. (24) adds two propagating directions; leave an interpolation margin.
        bounds = ((-2., 2.), (-2., 2.))
    axes = None
    if bounds is not None and not _traced(field.extent_x, field.extent_y, field.λ):
        steps = (float(field.λ)/(_OVERSAMPLING*float(field.extent_x)),
                 float(field.λ)/(_OVERSAMPLING*float(field.extent_y)))
        sizes = tuple(int(np.ceil((hi-lo)/h))+5 for (lo, hi), h in zip(bounds, steps))
        if quadrature or (sizes[0] <= _OVERSAMPLING*field.Nx and sizes[1] <= _OVERSAMPLING*field.Ny):
            axes = tuple(lo-2*h+bd.arange(n)*h for (lo, _), h, n in zip(bounds, steps, sizes))
    periodic = axes is None
    if periodic:
        if quadrature:
            raise ValueError("Keep physical-pixel geometry fixed under JAX jit.")
        nx, ny = _OVERSAMPLING*field.Nx, _OVERSAMPLING*field.Ny
        # Only the discrete transform of the centered pupil is periodic.
        A = bd.fft.fft2(values, s=(ny, nx))*field.dx*field.dy/field.λ
        A *= bd.exp(2j*bd.pi*(field.Nx//2)*bd.arange(nx)/nx)[None, :]
        A *= bd.exp(2j*bd.pi*(field.Ny//2)*bd.arange(ny)/ny)[:, None]
        u = bd.mod(alpha*field.dx/field.λ, 1)*nx
        v = bd.mod(beta*field.dy/field.λ, 1)*ny
    else:
        a, b = axes
        A = _fourier_amplitude(field, values, a, b, center)
        u, v = (alpha-a[0])/(a[1]-a[0]), (beta-b[0])/(b[1]-b[0])

    # Four Lagrange weights per axis interpolate the complex amplitude.
    indices, weights = [], []
    for t, size in ((u, A.shape[1]), (v, A.shape[0])):
        i = bd.floor(t).astype(int)
        if not periodic:
            i = bd.clip(i, 1, size-3)
        t = t-i
        weights.append((-t*(t-1)*(t-2)/6, (t+1)*(t-1)*(t-2)/2,
                        -(t+1)*t*(t-2)/2, (t+1)*t*(t-1)/6))
        indices.append(tuple((i+j-1) % size if periodic else i+j-1 for j in range(4)))
    ix, iy = indices
    wx, wy = weights
    result = bd.zeros_like(u, dtype=A.dtype)
    for j in range(4):
        row = sum(wx[i]*A[iy[j], ix[i]] for i in range(4))
        result = result + wy[j]*row
    return result*bd.exp(-2j*bd.pi*(center[0]*alpha+center[1]*beta)/field.λ)


def _check_distance(z):
    """Reject invalid distances when their value is available for inspection."""
    if not _traced(z) and (not np.isfinite(float(z)) or float(z) <= 0):
        raise ValueError("Angular Fresnel propagation requires a positive finite distance.")


def _traced(*values):
    """Return whether JAX is tracing any of these values."""
    if backend_functions.backend_name != "jax":
        return False
    import jax
    return any(isinstance(v, jax.core.Tracer) for v in values)
