import numpy as np
from scipy.interpolate import griddata

import drms
from datetime import datetime as dt_obj
from datetime import timedelta
from astropy.time import Time
import numpy as np
from sunpy.map import Map


#CRLT

#CRLN

def parse_tai_string(tstr,datetime=True):
        """function to convert T_REC into a datetime object"""
        year   = int(tstr[:4])
        month  = int(tstr[5:7])
        day    = int(tstr[8:10])
        hour   = int(tstr[11:13])
        minute = int(tstr[14:16])
        if datetime: return dt_obj(year,month,day,hour,minute)
        else: return year,month,day,hour,minute

def parse_iso_string_to_tai(tstr):
    """function to convert an ISO string to a TAI string"""
    year   = int(tstr[:4])
    month  = int(tstr[5:7])
    day    = int(tstr[8:10])
    hour   = int(tstr[11:13])
    minute = int(tstr[14:16])
    return f"{year}.{month:02d}.{day:02d}_{hour:02d}:{minute:02d}_TAI"


def get_active_region_center(ar_number, time):
    """function to get the center of an active region at a given time"""
    time_datetime = parse_tai_string(time)
    time_datetime_end = time_datetime + timedelta(hours=1)
    Time_end = Time(time_datetime_end)
    dateend, timeend = str(Time_end.tai).split(' ')
    time_end = dateend.replace('-','.')+'_'+timeend+'_TAI'

    c = drms.Client()
    name = f"hmi.sharp_cea_720s[][{time}-{time_end}][?(NOAA_AR =  {ar_number} )?]"
    keys, segments = c.query(f"{name}", key=drms.const.all, seg="continuum")

    if len(segments) == 0:
        return None

    no_ar = keys['NOAA_AR'][0]
    center_latitude = keys['LAT_FWTPOS'][0]
    center_longitude = keys['LON_FWTPOS'][0]

    return center_longitude, center_latitude, keys, segments


def spherical_pythagorean(ar_longitude, ar_latitude):
    # check if input is array
    if isinstance(ar_longitude, np.ndarray) and isinstance(ar_latitude, np.ndarray):
        arg_lon = np.cos(np.deg2rad(ar_longitude))
        arg_lat = np.cos(np.deg2rad(ar_latitude))
        return np.rad2deg(np.arccos(arg_lat.reshape(-1,1)*arg_lon.reshape(1,-1)))
    else:
        return np.rad2deg(np.arccos(np.cos(np.deg2rad(ar_longitude))*np.cos(np.deg2rad(ar_latitude))))

def cartesian_to_spherical(Bx, By, Bz):
    Bt = np.sqrt(Bx**2 + By**2 + Bz**2)
    B_inc = 180-np.rad2deg(np.arccos(Bx/Bt))

    B_az = np.zeros(Bx.shape)
    #B Azimuth different cases according to wikipedia
    B_az[np.where(Bx>0)] = np.rad2deg(np.arctan(By/Bx))[np.where(Bx>0)]

    B_az[np.where(Bx==0)] = np.rad2deg(np.pi/2*np.sign(By))[np.where(Bx==0)]

    B_az[np.where((Bx<0) & (By>=0))] = np.rad2deg(np.arctan(By/Bx))[np.where((Bx<0) & (By>=0))] + 180

    B_az[np.where((Bx<0) & (By<0))] = np.rad2deg(np.arctan(By/Bx))[np.where((Bx<0) & (By<0))] - 180

    B_az = B_az

    return Bt, B_inc, B_az

def download_dataset(segments, num, dataset_name='continuum'):
    """Download first dataset in segments"""
    url_hmi = 'http://jsoc.stanford.edu' + getattr(segments, dataset_name)[num]
    hdulist = fits.open(url_hmi)

    header = dict(keys.iloc[0])
    # times = Time(keys.iloc[0]["DATE-OBS"]) + TimeDelta(
    #         hdulist[1].data[:, keys.iloc[0]["TIME"]], format="sec")
    # wcs = WCS(header)
    data = hdulist[1].data
    hdulist.close()
    return data, header


def prep_transformation_grid_matrices(B, B0, Bc, L, L0, Lc, P):

    # prepare transformation matrices acc. to eq 1 and 2 from G. Allen Gary and M. J. Hagyard, 1989.
    a11 = -np.sin(B0)*np.sin(P)*np.sin(L-L0)+np.cos(P)*np.cos(L-0)
    a12 = -np.sin(B0)*np.cos(P)*np.sin(L-L0)-np.sin(P)*np.cos(L-0)
    a13 = -np.cos(B0)*np.sin(L-L0)

    a21 = -np.sin(B)*(np.sin(B0)*np.sin(P)*np.cos(L-L0)+np.cos(P)*np.sin(L-L0))-np.cos(B)*np.cos(B0)*np.sin(P)
    a22 = -np.sin(B)*(np.sin(B0)*np.cos(P)*np.cos(L-L0)-np.sin(P)*np.sin(L-L0))+np.cos(B)*np.cos(B0)*np.cos(P)
    a23 = -np.cos(B0)*np.sin(B)*np.cos(L-L0)+np.sin(B0)*np.cos(B)

    a31 = np.cos(B)*(np.sin(B0)*np.sin(P)*np.cos(L-L0)+np.cos(P)*np.sin(L-L0))-np.sin(B)*np.cos(B0)*np.sin(P)
    a32 = -np.cos(B)*(np.sin(B0)*np.cos(P)*np.cos(L-L0)-np.sin(P)*np.sin(L-L0))+np.sin(B)*np.cos(B0)*np.cos(P)
    a33 = np.cos(B)*np.cos(B0)*np.cos(L-L0)+np.sin(B)*np.sin(B0)

    R_eq1 = np.array([[a11, a12, a13], [a21, a22, a23], [a31, a32, a33]])

    c11 = np.cos(P)*(np.cos(Lc-L0))-np.sin(P)*np.sin(B0)*np.sin(Lc-L0)
    c12 = np.cos(P)*(-np.sin(Bc)*np.sin(Lc-L0))-np.sin(P)*(np.cos(B0)*np.cos(Bc) + np.sin(B0)*np.sin(Bc)*np.cos(Lc-L0))
    c21 = np.sin(P)*(np.cos(Lc-L0))+np.cos(P)*np.sin(B0)*np.sin(Lc-L0)
    c22 = np.sin(P)*(-np.sin(Bc)*np.sin(Lc-L0))+np.cos(P)*(np.cos(B0)*np.cos(Bc) + np.sin(B0)*np.sin(Bc)*np.cos(Lc-L0))

    R_eq2 = np.array([[c11, c12], [c21, c22]])



    return R_eq1, R_eq2


def interpolate_to_new_grid(R_eq2, Bvec, nt, ny, nx, ndep):

    # Vectorized interpolation: (3, nt, ndep) dimensions remain the same
    Bvec_interp = np.zeros_like(Bvec)  # Initialize result array

    # create coordinate grid
    y_new = np.linspace(-ny/2*0.0375*2, ny/2*0.0375*2, ny*2) # interpolate to resolution grid, with a factor of 2 for Nyquist criterion
    x_new = np.linspace(-nx/2*0.0375*2, nx/2*0.0375*2, nx*2)
    Y_new, X_new = np.meshgrid(y_new, x_new)

    # create coordinate grid
    y_old = np.linspace(-ny/2*0.0375*2, ny/2*0.0375*2, ny) # original grid
    x_old = np.linspace(-nx/2*0.0375*2, nx/2*0.0375*2, nx)
    Y_old, X_old = np.meshgrid(y_old, x_old)


    # create helioprojective grid
    xy_grid = np.array([X_new.flatten(), Y_new.flatten()])
    xy_grid_old = np.array([X_old.flatten(), Y_old.flatten()])

    # transform grid to line of sight frame:
    # xylos_grid = np.einsum('ij,aj->ai',R_eq2, xy_grid)
    xylos_grid = R_eq2@xy_grid_old

    # print(xylos_grid.shape, xy_grid.shape, Bvec_interp[0,0,:,:,0].flatten().shape)
    # # Projection to new grid through interpolation
    # for ii in range(3):
    #     for tt in range(nt):
    #         for dep in range(ndep):
    #             Bvec_interp[ii,tt,:,:,dep] = griddata(xy_grid.T, Bvec[ii,tt,:,:,dep].flatten(order='F'), xylos_grid.T, method='linear').reshape(ny, nx, order='F') # try to vectorize at least along height. Maybe also along time.



    # Reshape Bvec into shape (3, nt, ndep, ny*nx) for efficient interpolation
    Bvec_reshaped = Bvec.reshape(3,nt,ny*nx,ndep, order='F')
    Bvec_reshaped = np.moveaxis(Bvec_reshaped, 2, 0)  # Move the flattened grid to the first axis

    # # Interpolate all components (3), time steps (nt), and depths (ndep) at once
    Bvec_interp = griddata(
        xylos_grid.T,  # Original coordinates
        Bvec_reshaped,  # Flattened values to interpolate
        xy_grid.T,  # New coordinates
        method='linear'
    ).reshape(ny*2, nx*2, 3, nt, ndep, order='F')  # Reshape back

    # print(Bvec_interp.shape)

    # # Transpose to match original layout (if needed)
    Bvec_interp = np.moveaxis(Bvec_interp, 2, 0)
    # print(Bvec_interp.shape)

    Bvec_interp = Bvec_interp.transpose(0, 3, 1, 2, 4)
    # print(Bvec_interp.shape)

    Bstr, Binc, Bazi = to_sphr(Bvec_interp)

    return Bstr, Binc, Bazi, Bvec_interp, xy_grid, xylos_grid


def interpolate_map_to_new_grid(R_eq2, map, nt, ny, nx, ndep):

    # Vectorized interpolation: (3, nt, ndep) dimensions remain the same
    vec_interp = np.zeros_like(map)  # Initialize result array

    # create coordinate grid
    y_new = np.linspace(-ny/2*0.0375*2, ny/2*0.0375*2, ny*2) # interpolate to resolution grid, with a factor of 2 for Nyquist criterion
    x_new = np.linspace(-nx/2*0.0375*2, nx/2*0.0375*2, nx*2)
    Y_new, X_new = np.meshgrid(y_new, x_new)

    # create coordinate grid
    y_old = np.linspace(-ny/2*0.0375*2, ny/2*0.0375*2, ny) # original grid
    x_old = np.linspace(-nx/2*0.0375*2, nx/2*0.0375*2, nx)
    Y_old, X_old = np.meshgrid(y_old, x_old)


    # create helioprojective grid
    xy_grid = np.array([Y_new.flatten(), X_new.flatten()])
    xy_grid_old = np.array([Y_old.flatten(), X_old.flatten()])

    # transform grid to line of sight frame:
    xylos_grid = R_eq2 @ xy_grid_old


    # Reshape Bvec into shape (3, nt, ndep, ny*nx) for efficient interpolation
    vec_reshaped = map.reshape(nt,ny*nx,ndep, order='F')
    vec_reshaped = np.moveaxis(vec_reshaped, 1, 0)  # Move the flattened grid to the first axis
    print(vec_reshaped.shape)
    # # Interpolate all time steps (nt), and depths (ndep) at once
    vec_interp = griddata(
        xylos_grid.T,  # Original coordinates
        vec_reshaped,  # Flattened values to interpolate
        xy_grid.T,  # New coordinates
        method='linear'
    ) # Reshape back

    # print(Bvec_interp.shape)

    # # Transpose to match original layout (if needed)
    vec_interp = np.moveaxis(vec_interp, 1, 0)
    # print(Bvec_interp.shape)
    vec_interp = vec_interp.reshape(nt, ny*2, nx*2, ndep, order='F')
    # print(Bvec_interp.shape)

    return vec_interp




def to_sphr(Bvec):

    Bstr = np.linalg.norm(Bvec, axis=0)
    Binc = np.rad2deg(np.arccos(Bvec[2,...]/Bstr))
    Bazi = np.arctan2(Bvec[1,...], Bvec[0,...])-np.pi/2
    Bazi[Bazi<0] += 2*np.pi

    return Bstr, Binc, Bazi

def transform_to_LRF(Bvecdsh, R_eq1):

    Bhvect = np.einsum('ij,jaklm->iaklm', R_eq1, Bvecdsh)

    return Bhvect

def get_nodes(_map):

    idx = []

    _map_ns = _map.copy()
    _map_ns/=np.nanmean(_map_ns)

    grad1 = np.zeros(_map_ns.shape)
    grad2 = np.zeros(_map_ns.shape)

    for nd in range(_map_ns.shape[-1]-1):
        grad1[...,nd] = _map_ns[...,nd+1] - _map_ns[...,nd]
    for nd in range(_map_ns.shape[-1]-2):
        grad2[...,nd] = grad1[...,nd+1] - grad1[...,nd]

    idx = np.argwhere(grad2 > 0.0001)
    idx = np.unique(idx.T[-1])+1 # only get the unique indexes of the nodes from the last dimension, and subtract 1 to get the correct index

    idx = np.insert(idx, 0, 0)
    idx = np.insert(idx, len(idx), _map_ns.shape[-1]-1)

    return idx


def plot_grid(
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    n_lines: int,
    line_points: int,
    map_func,
    ax=None,
    nx=0,
    ny=0
):
    """
    Plot a transformation of a regular grid.

    :param xmin: Minimum x value
    :param xmax: Maximum x value
    :param ymin: Minimum y value
    :param ymax: Maximum y value
    :param n_lines: Number of lines per axis
    :param line_points: Number of points per line
    :param map_func: Function to map the grid points to new coordinates
    """
    # List for gathering the lines into.
    lines = []

    # Iterate over horizontal lines.
    for y in np.linspace(ymin, ymax, n_lines):
        lines.append([map_func(x, y) + (nx//2, ny//2) for x in np.linspace(xmin, xmax, line_points)])

    # Iterate over vertical lines.
    for x in np.linspace(xmin, xmax, n_lines):
        lines.append([map_func(x, y) + (nx//2, ny//2) for y in np.linspace(ymin, ymax, line_points)])

    # Plot all the lines.
    for i, line in enumerate(lines):
        p = i / (len(lines) - 1)  # Normalize to 0-1.
        # Transpose the list of points for passing to plot.
        if ny is not None and nx is not None:
            xs, ys = zip(*line)

        # Get the line color from the colormap.
        if ax is None:
            plt.plot(xs, ys, color='gray')
            plt.text(0.2, ys[0]*1.05, f'{p:.2f}', fontsize=8)
        else:
            ax.plot(xs, ys, color='gray')



def field_test(amp=1.0, nx=50, ny=50):
    """
    Creates a test magnetic field 2D array

    Parameters
    ----------
    amp : float
        Maximum strength of the magnetic field
    nx, ny : integer
        Size of the map in each dimension

    """
    x01=0.0; y01=0.0; x02=0.0; y02=0.5; sigma=1.0; amp=1.0
    bz0 = np.zeros((nx,ny))
    for j in range(ny):
        for i in range(nx):
            bz0[i,j]= amp*((1.0/((((i-(nx/2.0))/(nx/2.0))-x01)**2+(((j-(ny/2.0))/(ny/2.0))-y01)**2+1.0**2)**(3.0/2.0))-
                      (1.0/((((i-(nx/2.0))/(nx/2.0))-x02)**2+(((j-(ny/2.0))/(ny/2.0))-y02)**2+1.0**2)**(3.0/2.0)))
    return bz0



def potential_extrapolation(Bz, zz=[0.0], pixel=[0.1,0.1]):
    """
    Computes a potential extrapolation from the observed vertical field.
    It uses a fast implementation in the Fourier space.

    Parameters
    ----------
    Bz : ndarray
        2D array of dimensions (ny, nx) in Gauss
    zz : ndarray
        1D array of dimensions (nz) in Mm
    pixel : ndarray
        1D array of dimensions (2) with the pixel size in arcsec

    Returns
    -------
    ndarray
       3D array of dimensions (nx,ny,nz) with the magnetic field vector

    Example
    --------
    >>> a = readimage('Bz.fits')
    >>> Bvector = potential_extrapolation(Bz, zz=[0.0,1.0], pixel=[0.1,0.1])

    :Authors:
        Ported from the IDL /ssw/packages/nlfff/idl/FFF.pro (by Yuhong Fan) by Carlos Diaz (ISP-SU 2020)
        and simplified to the vertical case.

    """

    # Simplifications to the pure vertical case:
    b0=0.; pangle=0.; cmd=0.; lat=0.; alpha = 0.; bc = 0.; lc = 0.
    axx = 1.0; axy = 0.; axz = 0.; ayx = 0.
    ayy = 1.0; ayz = 0.; azx = 0.; azz = 1.0

    Nt1, Ny1, Nx1 = Bz.shape
    nz = len(zz)
    dcterm = np.sum(Bz, axis=(1,2))/(float(Nx1)*float(Ny1))  # Flux imbalance

    Bz = Bz - np.expand_dims(dcterm, axis=(1,2))

    cxx = axx ; cxy = ayx; cyx = axy; cyy = ayy
    fa = np.fft.fft2(Bz, axes=(-2,-1))/(Ny1*Nx1) # Normalization IDL fft
    fa[:,0,0] = 0.0   # make sure net flux is zero


    kxi = np.array([2*np.pi/Nx1*np.roll(np.arange(Nx1)- int((Nx1-1)/2),int(-(Nx1-1)/2))]*Ny1)
    kyi = 2*np.pi/Ny1*np.roll(np.arange(Ny1)- int((Ny1-1)/2),int(-(Ny1-1)/2)).T
    kyi = np.matmul( np.expand_dims(kyi,axis=-1), np.ones((1,Nx1)))

    dxi,dyi = pixel[0], pixel[1]
    dxi = abs((149e3/206265.0)*dxi)
    dyi = abs((149e3/206265.0)*dyi) # pixel size in Mm.
    kxi = kxi/dxi ; kyi = kyi/dyi # radians per Mm
    kx = cxx*kxi + cyx*kyi ; ky = cxy*kxi + cyy*kyi ; kz2 = (kx**2+ky**2)
    k = np.sqrt(kz2-alpha**2.)
    kl2 = np.zeros_like(kz2) + kz2 * 1j
    kl2[0,0] = 1.0  # [0,0] is singular, do not divide by zero

    nt, ny, nx = Bz.shape
    # print(kl2.shape, k.shape)
    # Computing the vector field:

    iphihat0 = fa/kl2

    nz = len(zz);
    eps = 1e-10
    B = np.zeros((nt,ny,nx,nz,3))
    for iz in range(0,nz):
        iphihat = iphihat0*np.exp(-k*zz[iz])
        fbx = (k*kx-alpha*ky)*iphihat
        fby = (k*ky+alpha*kx)*iphihat
        fbz = complex(0.,1.)*(kz2)*iphihat

        B[:,:,:,iz,0] = np.flip(np.flip(np.real(np.fft.fft2(fbx,axes=(-1, -2))), axis=2) +eps, axis=1)
        B[:,:,:,iz,1] = np.flip(np.flip(np.real(np.fft.fft2(fby,axes=(-1, -2))), axis=2) +eps, axis=1)
        B[:,:,:,iz,2] = np.flip(np.flip(np.real(np.fft.fft2(fbz,axes=(-1, -2))), axis=2) +eps, axis=1)

    # Flux balance back
    B[:,:,:,:,2] = B[:,:,:,:,2] + np.expand_dims(dcterm, axis=(1,2,3))
    return B



def get_acute_angle(azimuth,reference,value=np.pi/2):
    """
    It outputs the closest azimuth to the reference (adding 180 degrees)

    Parameters
    ----------
    azimuth : ndarray
        2D array of dimensions (ny, nx) in degrees
    reference : float
        Reference angle to rotate the azimuth
    value: float
        Threshold to be applied to find the closest azimuth

    Returns
    -------
    ndarray
        2D array of dimensions (nx,ny) with the closest azimuth to the reference

    """
    index = np.abs(azimuth-reference) > value
    new_azimuth = azimuth.copy()
    new_azimuth[index] += np.pi
    return new_azimuth


def get_acute_angle_3d(azimuth,reference,value=90.):
    """
    It outputs the closest azimuth to the reference (adding 180 degrees)

    Parameters
    ----------
    azimuth : ndarray
        2D array of dimensions (ny, nx) in degrees
    reference : float
        Reference angle to rotate the azimuth
    value: float
        Threshold to be applied to find the closest azimuth

    Returns
    -------
    ndarray
        2D array of dimensions (nx,ny) with the closest azimuth to the reference

    """
    index = np.abs(azimuth-reference) > value
    new_azimuth = azimuth.copy()
    new_azimuth[index] += 180.
    return new_azimuth


def smooth_azimuth(azimap,value):
    """
    Smoothing of an azimuth map with values in the range [0, pi]

    Parameters
    ----------
    azimap : ndarray
        magnetic field azimuth of shape (1,), (nx) or (ny, nx)

    value: float
        Standard deviation for Gaussian kernel


    """
    from scipy.ndimage import gaussian_filter
    termA = np.sin(azimap*2.)
    termB = np.cos(azimap*2.)
    termA = gaussian_filter(termA,value)
    termB = gaussian_filter(termB,value)
    total = np.arctan2(termA,termB)
    total[total <0] = total[total <0] % (2*np.pi)
    return total/2.


def double2time(var):
        hh = int(np.floor(var / 3600))
        rest = var-hh*3600
        mm = int(np.floor(rest/60))
        rest -= mm*60
        ss = var - hh*3600 - mm*60
        lab = ":".join(("{0:02d}".format(hh),"{0:02d}".format(mm),"{0:06.3f}".format(ss)))
        return lab

