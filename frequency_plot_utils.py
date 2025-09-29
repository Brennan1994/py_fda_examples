import numpy as np
from scipy.stats import pearson3, norm
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

PLOT_TITLE = 'Flow Frequency'
PLOT_PROPS = dict(boxstyle='round', facecolor='white', alpha=0.5)
PLOT_XSCALE = ('function', (lambda x: norm.ppf(1-x), lambda x: norm.cdf(1-x)))
PLOT_XTICKS = [0.9999, 0.999, 0.99, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.002, 0.0001]
PLOT_XTICKLABELS = ['99.99%','99.9%','99%', '50%', '25%', '10%', '5%', '2%', '1%', '0.2%', '0.01%']
PLOT_XLABEL = 'Probability'
PLOT_YLABEL = 'Flow (cfs)'
PLOT_XLIM = (0.0001, 0.999)
PLOT_YSCALE = 'log'
PLOT_YLIM = (500, 100000)
PLOT_GRID = dict(which='both', axis='both', linestyle='--')

def set_flow_freq_plot(ax):
    ax.set_title('Flow Frequency')
    ax.set_xscale('function', functions=(norm_scale_transform_forward, norm_scale_transform_reverse))
    ax.set_xticks([0.9999, 0.999, 0.99, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.002, 0.0001])
    ax.set_xticklabels(['99.99%','99.9%','99%', '50%', '25%', '10%', '5%', '2%', '1%', '0.2%', '0.01%'])
    ax.set_xlabel('Probability')
    ax.set_ylabel('Flow (cfs)')
    ax.set_xlim(0.0001, 0.999)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ScalarFormatter())
    
    ax.set_ylim(500, 100000)
    ax.grid(True, which='both', axis='both', linestyle='--')
    ax.legend()
    return ax

def build_pearson3(mean, stddev, skew):
    return pearson3(skew=skew, loc=mean, scale=stddev)

def sample_flows(lp3, probabilities):
    flows = 10 ** lp3.ppf(1 - np.array(probabilities))
    return probabilities, flows

def norm_scale_transform_forward(x):
    return norm.ppf(1-x)
def norm_scale_transform_reverse(x):
    return norm.cdf(1-x)

def calculate_moments(data):
    """
    Calculate mean, standard deviation, and skewness of the input data array.
    Parameters:
        data (array-like): Input data.
    Returns:
        tuple: (mean, stddev, skew)
    """
    mean = np.mean(data)
    stddev = np.std(data, ddof=1)
    skew = ((np.mean((data - mean) ** 3)) /
            (stddev ** 3))
    return mean, stddev, skew

def calc_stedinger_plotting_position(peaks):
    n = len(peaks)
    sorted_peaks = sorted(peaks)
    non_exceedence_pps = [(i + 1) / (n + 1) for i in range(n)]
    exceedence_pps = [1 - p for p in non_exceedence_pps]
    return exceedence_pps, sorted_peaks