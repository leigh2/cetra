# Cambridge Exoplanet Transit Recovery Algorithm - CETRA
Exoplanet transit detection within the NVIDIA CUDA GPU framework.

## Change log
Note on version numbers: Python packaging ([PEP 440](https://peps.python.org/pep-0440/#integer-normalization)) ignores leading zeros, so v1.01 to v1.05 are versions 1.1 to 1.5 as far as pip and PyPI are concerned. From v1.6 onwards the GitHub tags will match.

* v1.05 (2026-11-30)
  * Added optional likelihood_ratio and n_obs_in_transit fields to the Transit class
  * LightCurve class gains the obs_counts array, which contains the number of observations contributing to each resampled point.
  * LightCurve.resample() return changed from 3-tuple to 4-tuple: (time, flux, flux_error, obs_counts) — this is a breaking change for anyone calling resample() directly.     
  * Added a method to the LightCurve class to obtain the number of observations in a Transit.
  * An empty period grid (e.g. a short light curve of a large star) now gives an empty PeriodicResult with a warning, instead of None. get_periodic_transits_above_snr_threshold() returns an empty list in that case, and the get_max_*_periodic_transit() methods warn and return None rather than raising.
  * Fixed the period search CUDA kernels reporting a finite depth and depth variance (with a NaN likelihood ratio) for periods where no reference time has at least 2 transits with data, e.g. due to large gaps. These periods now get a fully null periodogram entry.
  * New tests to cover the above as appropriate.
* v1.04 (2026-04-20)
  * Min and max durations as a function of period are now stored as TransitDetector attributes after period search.
  * Nicer \_\_repr\_\_ for the Transit class.
  * Deprecation warning for get_*_parameters methods of the LinearResult and PeriodicResult classes, in favour of replacements in the TransitDetector class. The former will be removed in a future release.
  * Deprecation warning for the TransitDetector.get_trend() method. I am stopping support for detrending within CETRA. There are many good alternatives available (see e.g. the [wotan](https://github.com/hippke/wotan) package). This method will be removed in a future release.
  * Added methods to the TransitDetector class to obtain multiple single or periodic signals above a given SNR threshold. This won't always be _ALL_ signals, it may fail to detect overlapping signals, so some looping might still be necessary. An example notebook has been added for demonstration.
  * Added documentation, available on ReadTheDocs.
* v1.03 (2026-01-20)
  * Implement wider duration limits for given period as per 
  [Talens G.J., et al., 2025, RNAAS, 9, 319](https://ui.adsabs.harvard.edu/abs/2025RNAAS...9..319T). 
  Code supplied by G.J. Talens (private communication). 
  This improves detection sensitivity at the cost of a modest performance hit (circa 15%), because more 
  durations are being tested for a given period. 
* v1.02 (2025-09-15)
  * even more verification for input arrays
  * fix duration grid bug
* v1.01 (2025-08-29)
  * additional input verification for input time arrays
  * fixed potential race condition in period search CUDA kernel
* v1.0 (2025-03-28): Initial release.

## Documentation

Available at [cetra.readthedocs.io](https://cetra.readthedocs.io/en/latest/).

## Overview

CETRA separates the transit detection task into a linear transit search followed 
by a phase-folding of the former into a periodic signal search, using a 
physically motivated transit model to improve detection sensitivity. Implemented 
with NVIDIA’s CUDA platform, it outperforms traditional methods like Box Least 
Squares and Transit Least Squares in both sensitivity and speed. It can also 
be used to identify transits that aren't periodic in the input light curve (AKA 
monotransits). CETRA is designed to be run on detrended light curves.

The transit detection algorithm has three setup stages, followed by two main stages:

* Setup:
  * The first setup step resamples the input light curve such that the cadence
    is regularised and data gaps are eliminated. New data points with no contributing 
    observations are null, with infinite uncertainty. This resampling means the 
    light curve point roughly corresponding to any point in time can be determined 
    efficiently.
  * The second setup step prepares a transit model for comparison to the resampled light 
    curve. Models with three values of impact parameter are provided, but the user is also
    free to supply their own. Input model points are evenly spaced in time, and the model is 
    scaled such that the maximum transit depth is 1. By default, the model has 1024 data 
    points, though this is configurable. The default number of points correspond to a maximum 
    error of ~1% in flux (mean ~0.1%), when taking the nearest model point for any point in time.
    The maximum error occurs where the flux gradient is largest (i.e. during ingress and egress).
  * The final setup step produces grids of durations and start times, and (when required) periods
    from user inputs (or default values). The user is also free to supply their own grids. The 
    reference time (t0) grid stride length is computed as a fraction of the minimum duration 
    (1% by default but user-configurable). Unless provided by the user, the duration and period 
    grids are computed using the same algorithms as TLS.
* The first main stage is the linear search. It traverses the grid of durations and t0, and 
  for each it calculates the maximum-likelihood transit depth, its variance, and its likelihood 
  ratio relative to a constant flux model. The grids of results can be interrogated to obtain 
  likely singular transits.
* The second main stage is the periodic signal search. It traverses a grid of periods, and for 
  each it phase-folds the arrays of depths, variances and likelihood ratios from the previous 
  stage, finding the maximum joint-likelihood ratio (again versus the constant flux model). 
  The corresponding joint-likelihood ratio, depth, depth variance, start time and duration are 
  recorded for each period grid point, from which a periodogram can be produced and periodic 
  signals identified.

A more thorough description of the algorithm can be found in the paper [Smith et al., 2025, MNRAS, 539, 297](https://ui.adsabs.harvard.edu/abs/2025MNRAS.539..297S).

## Installation

### Requirements

Requirements are the `numpy`, `scipy`, `pycuda` and `tqdm` python packages. The CUDA 
toolkit must also be installed, with nvcc available on the system path.<br>
See https://developer.nvidia.com/cuda-toolkit<br>
As long as the CUDA toolkit is installed, pip will take care of the installation of the 
python module dependencies.

### Installation

With the CUDA toolkit installed, the module can be installed using pip:

```shell
pip install cetra
```
or alternatively by cloning the git repository, and then installing via pip:

```shell
git clone https://github.com/leigh2/cetra.git
cd cetra
pip install .
```

### Running tests

Unit tests can be run through unittest or by navigating to the `tests` directory
and running `test_cetra.py` directly from the command line. 

## Basic usage

An example notebook demonstrating the usage of CETRA to identify the three planets of 
the HD 101581 system in TESS short cadence data is provided in the `examples` directory.

The most basic usage will involve creating a light curve instance with:

```python
from cetra import LightCurve
light_curve = LightCurve(times, fluxes, flux_errors)
```
where `times`, `fluxes`, and `flux_errors` are 1D arrays containing observation times 
(days), and the observed fluxes (normalised to baseline) and their errors, respectively.
This runs the resampling setup step mentioned above, by default it uses the median input
cadence, but the user can specify an alternative cadence if desired.

The transit detector can then be initialised with default parameters (incl. transit 
model) with:
```python
from cetra import TransitDetector
transit_detector = TransitDetector(light_curve)
```
This reads and resamples the default transit model, and generates the duration and t0 
grids as mentioned above. The user can specify or supply an alternative transit model, 
duration grid or t0 spacing here if they wish.

The linear search can then be run with:
```python
linear_result = transit_detector.linear_search()
```
`linear_result` is a `cetra.LinearResult` instance. The TransitDetector class has methods to probe the 
linear search results for the maximum likelihood or maximum SNR single transit.
For example, the maximum likelihood single transit can be obtained as a `cetra.Transit` instance with:
```python
monotransit_ml = transit_detector.get_max_likelihood_single_transit()
print(monotransit_ml)

# Transit(
#         t0=3017.123841601484, 
#         duration=0.0835449633883131, 
#         depth=0.00027097395, 
#         depth_error=2.6651789e-05, 
#         period=None
#        )
```
The equivalent method for the maximum SNR signal is `.get_max_snr_single_transit()`. 
Non-overlapping single transits above a given SNR threshold can be obtained with the
`.get_single_transits_above_snr_threshold(snr_threshold)` method, which returns a python list of `Transit` objects.

The periodic signal search can then be run over the default period grid specification with:
```python
periodic_result = transit_detector.period_search()
```
The user is free to specify or supply an alternative period grid at this stage. `periodic_result`
is a `cetra.PeriodicResult` instance. The TransitDetector class has methods to probe the 
periodic search results for the maximum likelihood or maximum SNR periodic transit.
For example, the maximum likelihood signal, as a `cetra.Transit` instance, can be obtained with:
```python
periodic_ml = transit_detector.get_max_likelihood_periodic_transit()
print(periodic_ml)

# Transit(
#         t0=3014.8518416020543, 
#         duration=0.06904542428786206, 
#         depth=0.00019935601, 
#         depth_error=8.626047e-06, 
#         period=4.465103568398068
#        )
```
The equivalent method for the maximum SNR signal is `.get_max_snr_periodic_transit()`. 
Non-overlapping periodic transits above a given SNR threshold can be obtained with the
`.get_periodic_transits_above_snr_threshold(snr_threshold)` method, which returns a python list of `Transit` objects.

## Acknowledgements
Leigh Smith acknowledges support from UKRI-STFC grants ST/X001628/1 and ST/X001571/1.
