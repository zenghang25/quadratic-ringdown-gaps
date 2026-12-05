"""Frozen equal-arm TDI-2 response in fractional frequency and A/E noise.

Distances are in light seconds. The propagation vector k points in the
direction travelled by the wave. h = h_plus - i h_cross. See LDC Manual
Eqs. (58) and (60) and Babak, Hewitson & Petiteau, arXiv:2108.01167.
"""
import math
from functools import lru_cache
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import toeplitz

C_LIGHT = 299792458.0
ARM = 2.5e9 / C_LIGHT
MSUN = 4.92549095e-6
MASS_SEC = 3.0e6 * MSUN
SKIES = ((0.2, 0.45), (1.3, 1.0))  # propagation longitude, latitude, rad
KERR = ((2,2,0),(2,2,1),(4,4,0),(4,4,1),(2,2,2),(2,1,0),(3,3,0),(3,2,0),(4,3,0))


def harmonic(l, m, theta):
    """Real spin-weight -2 spherical harmonic at phi=0, Wigner-d convention."""
    f = math.factorial
    norm = math.sqrt((2*l+1)/(4*math.pi) * f(l+2)*f(l-2)*f(l+m)*f(l-m))
    a, b = math.cos(theta/2), math.sin(theta/2)
    result = 0.0
    for j in range(max(0, 2-m), min(l+2, l-m)+1):
        den = f(l+2-j)*f(j)*f(m-2+j)*f(l-m-j)
        result += (-1)**(m-2+j) * a**(2*l+2-m-2*j) * b**(m-2+2*j) / den
    return norm * result


@lru_cache(maxsize=None)
def taps(sky):
    lon, lat = SKIES[sky]
    k = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    p = np.array([-np.sin(lon), np.cos(lon), 0.0])
    cross = np.cross(k, p)
    angles = 2*np.pi*np.arange(3)/3
    pos = ARM/np.sqrt(3)*np.column_stack((np.cos(angles), np.sin(angles), np.zeros(3)))
    xyz = {}
    for centre in range(3):
        for outer, arm_sign in [((centre-1)%3, 1), ((centre+1)%3, -1)]:
            for receiver, emitter, one_way_delay in [(centre, outer, 0), (outer, centre, 1)]:
                n = (pos[receiver]-pos[emitter])/ARM
                fp, fc = (n@p)**2 - (n@cross)**2, 2*(n@p)*(n@cross)
                pair = np.array([fp, fc])/(2*(1-n@k))
                # (1-D^2)(1-D^4) times the two return paths.
                for order, poly_sign in [(0,1),(2,-1),(4,-1),(6,1)]:
                    delay = (one_way_delay+order)*ARM
                    for vertex, offset, link_sign in [(emitter, ARM, 1), (receiver, 0, -1)]:
                        seconds = round(delay + offset + k@pos[vertex], 11)
                        xyz.setdefault(seconds, np.zeros((3,2)))[centre] += arm_sign*poly_sign*link_sign*pair
    rotation = np.array([[-1/np.sqrt(2),0,1/np.sqrt(2)], [1/np.sqrt(6),-2/np.sqrt(6),1/np.sqrt(6)]])
    delays = np.array(sorted(xyz))
    coeff = np.array([rotation @ xyz[x] for x in delays])  # tap, channel, polarization
    assert np.abs(coeff.sum(axis=0)).max() < 5e-13
    return delays/MASS_SEC, coeff


def modal_columns(t, omega, lm, theta, sky):
    delay, weights = taps(sky)
    transfer = np.einsum("dcp,dk->cpk", weights, np.exp(1j*delay[:,None]*omega))
    yp = np.array([harmonic(l,m,theta) for l,m in lm])
    yn = np.array([(-1)**l * harmonic(l,-m,theta) for l,m in lm])
    response = transfer[:,0,:]*(yp+yn) + 1j*transfer[:,1,:]*(yp-yn)
    return response[:,None,:]*np.exp(-1j*t[:,None]*omega)[None,:,:]


def strain_response(spline, start, t, sky):
    delay, weights = taps(sky)
    tau = start + t[None,:] - delay[:,None]
    if tau.min() < spline.x[0] or tau.max() > spline.x[-1]:
        raise ValueError("Missing waveform history for a retarded sample")
    h = spline(tau)  # complex h_plus - i h_cross, any number of signals
    return np.einsum("dc,dtk->ctk",weights[:,:,0],h.real) - np.einsum("dc,dtk->ctk",weights[:,:,1],h.imag)


def covariance(t):
    dt = (t[1] - t[0])*MASS_SEC
    fft_length = 32768
    f = np.fft.rfftfreq(fft_length, dt)
    f[0] = f[1]  # continuous, finite low-frequency limit for TDI 2
    x = 2*np.pi*f*ARM
    poms = (1.5e-11)**2*(1+(0.002/f)**4)*(2*np.pi*f/C_LIGHT)**2
    pacc = (3e-15)**2*(1+(0.0004/f)**2)*(1+(f/0.008)**4)/(2*np.pi*f*C_LIGHT)**2
    cs, sn = np.cos(x), np.sin(x)
    psd1 = 8*sn**2*(4*(1+cs+cs**2)*pacc+(2+cs)*poms)
    sxx = 16*sn**2*(2*(1+cs**2)*pacc+poms)
    sxy = -8*sn**2*cs*(4*pacc+poms)
    assert np.allclose(psd1, sxx-sxy, atol=0, rtol=1e-12)
    corr = np.fft.irfft(4*np.sin(2*x)**2*psd1, n=fft_length)[:len(t)]
    return toeplitz(corr/corr[0])


def right_side(data, t, start, theta, sky, include_linear44=False):
    modes = list(map(tuple,data["modes"]))
    weights = np.array([harmonic(l,m,theta) for l,m in modes])
    real_data = data["h"] * weights
    no4 = np.array([abs(m)!=4 for l,m in modes])
    only22 = np.array([l==2 and abs(m)==2 for l,m in modes])
    nr = np.column_stack([real_data.sum(axis=1),real_data[:,no4].sum(axis=1),real_data[:,only22].sum(axis=1)])
    raw = strain_response(CubicSpline(data["t"], nr, axis=0), start, t, sky)
    frequencies = np.r_[data["omega"], 2*data["omega"][0]]
    ld = [pair[:2] for pair in KERR] + [(4,4)]
    ae = modal_columns(t,frequencies,ld,theta,sky)
    z = np.exp(-1j*t[:,None]*frequencies)
    amps = np.zeros(len(frequencies), complex)
    idx = np.searchsorted(data["t"], start+t)
    assert np.allclose(data["t"][idx],start+t)
    for lm, subset in [((2,2),[0,1]),((4,4),[2,3,9])]:
        design = np.column_stack((z[:,subset],np.ones(len(t))))
        amps[subset] = np.linalg.lstsq(design,data["h"][idx,modes.index(lm)],rcond=None)[0][:-1]
    signal = (ae @ amps).real
    offsets = np.broadcast_to(np.eye(2)[:,None,:],(2,len(t),2))
    cols = [offsets, ae[:,:,:4].real, -ae[:,:,:4].imag]
    # Instrument transfer and temporal phase both change with the common Kerr parameters.
    step = 1e-4
    directions = (-frequencies[:4], data["domega"][:4])
    for direction in directions:
        a = modal_columns(t,frequencies[:4]+step*direction,ld[:4],theta,sky)
        b = modal_columns(t,frequencies[:4]-step*direction,ld[:4],theta,sky)
        cols.append((((a-b) @ amps[:4]).real/(2*step))[:,:,None])
    cols.extend([ae[:,:,4:9].real,-ae[:,:,4:9].imag, ae[:,:,9:10].real,-ae[:,:,9:10].imag,
                 signal[:,:,None],raw])
    if include_linear44:
        cols.append(((ae[:,:,2:4] @ amps[2:4]).real)[:,:,None])
    return np.concatenate(cols,axis=2), np.r_[amps[-1].real,amps[-1].imag], -1/frequencies[-1].imag
