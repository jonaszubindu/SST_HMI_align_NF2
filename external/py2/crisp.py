"""
CRISP class: Generates a theoretical CRISP tranmission profile based on different approximations.
Author: Jaime de la Cruz Rodriguez (ISP-SU 2015)
Dependencies: crisp_ref.txt

Usage: 

import crisp as c
fpi = c.crisp(6302)
tw = (np.arange(101)-50)*0.01
tr = fpi.dual_fpi(tw)      # Assumes parallel rays.
tr = fpi.dual_fpi_conv(tw) # includes the convergence of the beam at f165, fast approximation.
tr = fpi.dual_fpi_full(tw) # includes the convergence of the beam at f165, more accurate a bit slower.

"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf
import os

# ************************************************

def aperture_s(pnx,pny,rc):
    x = (np.arange((pnx*pny), dtype=np.float64).reshape((pny,pnx)) % pnx) - pnx // 2
    y = np.ascontiguousarray(x.T)
    r0 = rc*(pny)
    res = 0.5 + 0.5*erf(5.0*(r0-np.sqrt(x**2 + y**2)))
    return np.int32(np.round(res))

# ************************************************

def fp_angles(ap,FR,tilt_angle):
    r_mean = 2.0*np.sqrt(ap.sum()/np.pi) #calculate mean radius from area of ap, normalise to 0.5:
    ny, nx = ap.shape
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing='xy')
    xap = (x*ap).sum()/ap.sum()
    
    x = (x-xap)/r_mean
    y = (y-(y*ap).sum()/ap.sum())/r_mean

    alpha = tilt_angle/(2.0*FR) #Optimal (=minimum) tilt angle to eliminate ghost images
    
    #t,'FPI tilt angle (degrees): ',alpha*#r.d
    dum=x**2+(y-FR*np.tan(alpha))**2
    beta=np.arctan(np.sqrt(dum)/FR)
    
    return beta

# ************************************************

def hist2D(ap,alpha1,alpha2,nrays1,nrays2):

    betap_1=alpha1**2
    betap_2=alpha2**2

    ny, nx = ap.shape
    nap = round(ap.sum())
    dum = np.zeros((2,nap))

    mask = ap > 0
    dum[0] = betap_1[mask]
    dum[1] = betap_2[mask]
    
    beta1_min=dum[0].min(); beta1_max=dum[0].max(); dbeta1=(beta1_max-beta1_min)/nrays1
    beta2_min=dum[1].min(); beta2_max=dum[1].max(); dbeta2=(beta2_max-beta2_min)/nrays2
    
    beta1 = beta1_min+dbeta1*0.5+np.arange(nrays1, dtype=np.float64)*dbeta1
    beta2 = beta2_min+dbeta2*0.5+np.arange(nrays2, dtype=np.float64)*dbeta2
    
    dum1 = np.int32((dum[0]-beta1_min)/dbeta1-1.e-5) #To make sure biggest value ends up in last bin
    dum2 = np.int32((dum[1]-beta2_min)/dbeta2-1.e-5) #To make sure biggest value ends up in last bin
    n_betah=np.zeros((nrays2,nrays1)) #Make 2D histogram

    
    for n in range(nap):
        n_betah[dum2[n],dum1[n]] += 1

    n_betah /= n_betah.sum() # Normalize
    betah    = np.zeros((2,nrays2,nrays1))

    for n in range(nrays2):
        for m in range(nrays1):
            betah[0,n,m]=beta1[m]
            betah[1,n,m]=beta2[n]
    
    betah = np.sqrt(betah)
    
    return betah, n_betah
# *******************************************

def get_psi2(lam0,dlam,h,n,beta1, pre_cond=1):

    nlam = dlam.size
    nrays = beta1.shape[-1]
    psi2=np.zeros((nrays,nlam))
    
    if pre_cond == 0:
        c_fac=2*np.pi*n*h/(lam0+dlam)
        for n in range(nrays):
            psi2[n,0] = c_fac*np.cos(beta1[n])
            
    else:
        m0=int(0.5+h*n/(lam0*0.5))
        h0=m0*lam0/(2.*n) #define h0 to allow subtraction of multiples of 2*Pi
        eps=h-h0          #residual cavity "error"
        c_fac=2.*np.pi*n*h0/lam0 #NOTE: => psi2=psi/2 !!
        dum_lam = dlam/lam0

        dum_beta = beta1*beta1*0.5 #Vector of values
        dum_eps = eps/h0
        
        const = dum_eps-dum_lam+dum_lam*dum_lam
        
        for n in range(nrays):
            psi2[n]=const-dum_beta[n]
            
        psi2=c_fac*psi2
        
    sin2p=np.sin(psi2)
    sin2p=sin2p*sin2p   #Corresponds to (sin(psi/2))^2
    
    return sin2p

# **********************************************************************

class crisp:
    def __init__(self, w0, tilt_LR = 1.0):
        inam = "crisp::__init__: "

        
        # refractive indexes for etalon cavities (=1 for air-spaced etalons).
        self.n_hr=1.0; self.n_lr=1.0
        self.FR = 165.0
        
        # get reflectivity files
        this_dir, this_filename = os.path.split(__file__)
        self.dfile = os.path.join(this_dir, "crisp_data","crisp_ref.txt")
        if(not os.path.isfile(self.dfile)):
            print(inam + "ERROR, reflectivities file not found in "+ self.dfile)
            return 0
        self.w0 = float(w0)
        self.read_reflectivity(self.w0)
        

        # Init cavity separations
        shr = 787.e4
        nhr = int(0.5 + shr*self.n_hr / (self.w0 * 0.5)) 
        self.hc = nhr * self.w0 * 0.5
        #
        slr = 295.5e4
        nlr = int(0.5 + slr*self.n_lr / (self.w0 * 0.5)) 
        self.lc = nlr * self.w0 * 0.5
  
        # other parameters
        self.pi2 = 2.0 * 3.1415926535897932384626433832
        self.calp = np.cos(np.sqrt(np.asarray((0.04691007703067,0.23076534494716, 0.50,0.76923465505284,0.95308992296933), dtype='float64')*(0.5/165.)**2)) * self.pi2
        self.wng = np.asarray((0.11846344252809,0.23931433524968,0.28444444444444,0.23931433524968,0.11846344252809), dtype='float64')
        

        # FSR
        self.hfsr = self.w0**2 / (2.0 * self.hc + self.w0)
        self.lfsr = self.w0**2 / (2.0 * self.lc + self.w0)

        
        # Parameters for the more accurate representation from G. Scharmer
        
        self.nrays_HR = 8 # Number of rays used to represent pupil for HR etalon
        self.nrays_LR = 4 # Number of rays used to represent pupil for LR etalon

        
        # Pupil support parameters. This is a 512x512 array with 248 pixel radius round pupil.
        
        self.nl = 2*256
        self.nr = 248

        
        # Only LR etalon should be tilted (1 = optimum).
        
        self.tilt_HR = 0.0
        self.tilt_LR = tilt_LR

        self.ap = aperture_s(self.nl,self.nl,self.nr/self.nl)
        
        beta_fpi1 = fp_angles(self.ap, self.FR, self.tilt_HR)/self.n_hr # Inclination angles in pupil plane within cavity, HR etalon
        beta_fpi2 = fp_angles(self.ap, self.FR, self.tilt_LR)/self.n_lr # Inclination angles in pupil plane within cavity, LR etalon        

        self.betah, self.n_betah = hist2D(self.ap,beta_fpi1,beta_fpi2,self.nrays_HR,self.nrays_LR)

        self.blueShift = self.getBlueShift()
        
    # -------------------------------------------------------------------

    def read_reflectivity(self, w0):
        inam = "crisp::read_reflectivity: "
        w, l, h = np.loadtxt(self.dfile, dtype='float64', unpack=True)

        ma = np.max(w)
        mi = np.min(w)
        
        if((w0 > ma) or (w0<mi)):
            print(inam + "Warning, w0={0} is outside the valid range [{1}, {2}], taking value at the edge".format(w0, int(mi), int(ma)))
            w0 = np.max((np.min((w0, ma)), mi))
            
            
        self.lr = np.interp(w0, w, l)
        self.hr = np.interp(w0, w, h)
        print(inam + "(RL,RH)[{0}] = ({1}, {2})".format(w0, self.lr, self.hr))
        

    # -------------------------------------------------------------------

    def getBlueShift(self, erh=0.0):
        n = 2001
        tw = (np.arange(n)-n//2) * 0.001


        tr = self.dual_fpi_conv(tw, erh=erh)

        cg = (tr*tw).sum() / tr.sum()

        return cg
        
    
    # -------------------------------------------------------------------

    def dual_fpi(self, wav, ang = 0.0, erh = 0.0, erl = 0.0, ech = 0.0, ecl = 0.0):
        
        # Total reflectivity
        thr = self.hr  + erh
        tlr = self.lr  + erl


        # Finesse
        fhr = 4.0 * thr / (1.0 - thr)**2
        flr = 4.0 * tlr / (1.0 - tlr)**2


        # Phase
        ca = self.pi2 * np.cos(ang)
        phr = self.hc * ca
        plr = self.lc * ca

  
        # Transmission profiles
        return(1.0 / (1.0 + flr * np.power(np.sin(plr / (wav + ecl + self.w0)),2)) * \
               1.0 / (1.0 + fhr * np.power(np.sin(phr / (wav + ech + self.w0)),2)))


    # -------------------------------------------------------------------

    def getwidth(self, telecentric=True, erh=0.0):
        n = 2001
        tw = (np.arange(n)-n//2) * 0.001

        if(telecentric):
            tr = self.dual_fpi_conv(tw, erh=erh)
        else:
            tr = self.dual_fpi(tw, erh=erh)

        dum = np.argmax(tr)
        
        return( abs(np.interp(0.5, tr[0:dum+1], tw[0:dum+1]) - \
                    np.interp(0.5, tr[-1:dum:-1], tw[-1:dum:-1])) )


    # -------------------------------------------------------------------

    def dual_fpi_conv(self, wav, erh = 0.0, erl = 0.0, ech = 0.0, ecl = 0.0):
        """
        Fast approximation to account for the telecentricity of the beam.
        We define the quadrature in the __init__ method in a r**2 fashion
        as proposed by G. Scharmer. This reduces the need for many angles.
        
        In this case we use a Gauss-Legendre quadrature
        """
        # Total reflectivity
        thr = self.hr  + erh
        tlr = self.lr  + erl


        # Finesse
        fhr = 4.0 * thr / (1.0 - thr)**2
        flr = 4.0 * tlr / (1.0 - tlr)**2


        # Phase
        trans = np.zeros(wav.shape, dtype='float64')
  
        phr = self.calp * self.hc
        plr = self.calp * self.lc

        wav1 = wav + self.w0

        # Integrate over the beam
        for n in range(self.calp.size):
            trans += (1.0 / (1.0 + fhr * np.power(np.sin(phr[n] / (wav1 + ech)),2))) * \
              (1.0 / (1.0 + flr * np.power(np.sin(plr[n] / (wav1 + ecl)),2))) * \
              self.wng[n]
                     
        return(trans)

    # -------------------------------------------------------------------

    def _dual_fpi_profile(self,rhr,sin2p_hr,rlr,sin2p_lr,n_betah):
        
        nrays_hr, nlam = sin2p_hr.shape[0:2]
        nrays_lr = sin2p_lr.shape[0]
        
        F_hr = 4.0 * rhr/(1.-rhr)**2
        F_lr = 4.0 * rlr/(1.-rlr)**2
        
        i_transm_hr = 1./(1.+F_hr*sin2p_hr)
        i_transm_lr = 1./(1.+F_lr*sin2p_lr)

        int_profile = np.zeros(nlam)

        for n in range(nrays_lr):
            for m in range(nrays_hr):
                int_profile += i_transm_hr[m,:] * i_transm_lr[n,:] * n_betah[n,m]

        return int_profile
    
    # -------------------------------------------------------------------


    def dual_fpi_full(self, dwav, erh = 0.0, erl=0.0):

        thr = self.hr  + erh
        tlr = self.lr  + erl
        
        # Calculate (sin(psi/2))^2 for each etalon
        
        sin2p_HR = get_psi2(self.w0,dwav,self.hc,self.n_hr,self.betah[0,0,:]) 
        sin2p_LR = get_psi2(self.w0,dwav,self.lc,self.n_lr,self.betah[1,:,0])
        
        transm_profile = self._dual_fpi_profile(thr,sin2p_HR,tlr,sin2p_LR,self.n_betah)

        return transm_profile

