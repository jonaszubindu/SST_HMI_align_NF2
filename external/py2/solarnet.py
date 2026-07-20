from astropy.io import fits
import numpy as np

class solarnet:

    def _populateWavelength(self):
        idx = -1
        for ii in range(1, len(self.io)):
            if(self.io[ii].header['EXTNAME'] == 'WCS-TAB'):
                idx = ii
                break
        if(idx == -1):
            if(self.verbose):
                print("solarnet::_populateWavelength: Could not find wavelength array extension")
                self.wav = None
                self.cw  = 0
        else:
            self.wav = np.float64(self.io[idx].data[0][0][0,:,0,0,2])*10
            self.cw = np.rint(np.int32(np.median(self.wav)))
            self.iwav = np.int32(np.rint((self.wav-self.cw)*1000))

    def _populateCmap(self):
        idx = -1
        for ii in range(1, len(self.io)):
            if(self.io[ii].header['EXTNAME'] == 'WCSDVARR'):
                idx = ii
                break
        if(idx == -1):
            if(self.verbose):
                print("solarnet::_populateCmap: Could not find cavity map array extension")
            self.cmap = None

        else:
            self.cmap = self.io[idx].data

            
    def __init__(self, filename, mode = 'readonly', verbose=True):

        self.verbose = verbose
        self.io = fits.open(filename, mode, ignore_missing_end=True)
        self.dat= self.io[0].data
        
        self._populateWavelength()
        self._populateCmap()

    

def time2double(var, dir=0):
    if(dir == 0):
        tmp = var.split(":")
        res = float(tmp[0])*3600.0 + float(tmp[1])*60. + float(tmp[2])
        return res
    else:
        hh = int(np.floor(var / 3600))
        rest = var-hh*3600
        mm = int(np.floor(rest/60))
        rest -= mm*60
        ss = var - hh*3600 - mm*60
        lab = ":".join(("{0:02d}".format(hh),"{0:02d}".format(mm),"{0:06.3f}".format(ss)))
        return lab
    
class solarnetWB:
    def __init__(self, filename, mode='readonly', verbose=True):
        self.verbose = verbose
        self.io = fits.open(filename, mode, ignore_missing_end=True)
        self.dat= self.io[0].data
        

        self._populate_time()

        
    def _populate_time(self):
        self.times = None
        for ii in range(1, len(self.io)):
            if "TIME" in self.io[ii].header["TTYPE1"]:
                self.times = np.float64(self.io[1].data[0][0][:,0,0,-1])
                self.stimes = [None]*len(self.times)
                for jj in range(len(self.times)):
                    self.stimes[jj] = time2double(self.times[jj], dir=1)
                
                return True

        if(self.verbose):
            print("[warning] solarnetWB: could not find TIME stamps in the FITS cube")
        return False
