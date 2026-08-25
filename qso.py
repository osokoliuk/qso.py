import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.optimize import fsolve
from scipy.ndimage import gaussian_filter
import scipy
from scipy.optimize import brentq
import matplotlib as mpl
from matplotlib.ticker import MultipleLocator, AutoMinorLocator
from scipy.cluster.hierarchy import linkage, fcluster
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib import colormaps

# Matplotlib plot setup, can be removed (LaTeX turned on by default)
plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

# Some free parameters to be fixed
optimal = False
x_i = 50
dz = 0.0001
doublet_tol = 0.001
ew_ratio_tol = 0.5
min_lines = 5
x_down = 4000
x_up = 7000
sigma_arr = np.linspace(0.1, 100, 100)
smoothing_not_optimal = 25
upper_limit_flux = 0.995
z_min = 0.0
z_max = 3.2
root_range = 50
n_sigma = 4
n_sigma_inflection = 1

# Import spectrum and the fitted continuum in the case when the spectrum is not actually normalised
hdul = fits.open("../J0942_flux.fits")
flux = np.array(hdul[0].data)
hdul = fits.open("../J0942_wav.fits")
wave = np.array(hdul[0].data)
hdul = fits.open("../J0942_cont.fits")
cont = np.array(hdul[0].data)
hdul = fits.open("../J0942_rms2.fits")
rms2 = np.array(hdul[0].data)

# A list of standard lines, their oscillator strengths and wavelengths to be used for fitting
standard_lines = pd.DataFrame(
    [
        ("Ly-g", 972.5368, None, 0.029000),
        ("Ly-b", 1025.7223, None, 0.079120),
        ("Ly-a", 1215.6701, None, 0.416400),
        ("C IV (1)", 1548.204, "CIV", 0.189900),
        ("C IV (2)", 1550.781, "CIV", 0.094750),
        ("Mg II (1)", 2796.3470456, "MgII", 0.06776655),
        ("Mg II (2)", 2803.5242094, "MgII", 0.03366858),
    ],
    columns=["element", "wavelength", "doublet_id", "oscillator_strength"],
)


def find_roots(x, y, xmin, xmax):
    interp = scipy.interpolate.interp1d(x, y, kind="linear")

    candidates = []

    for xi, yi in zip(x, y):
        if xmin <= xi <= xmax and np.isclose(yi, 0):
            candidates.append(xi)

    for x1, x2, y1, y2 in zip(x[:-1], x[1:], y[:-1], y[1:]):
        if x2 < xmin or x1 > xmax:
            continue

        if y1 * y2 < 0:
            root = x1 - y1 * (x2 - x1) / (y2 - y1)

            if xmin <= root <= xmax:
                candidates.append(root)

    return np.unique(np.round(candidates, 14))


def inflection_points(y, n_sigma_inflection=2):
    d1 = np.gradient(y)
    d2 = np.gradient(d1)

    sigma_d2 = np.std(d2)
    threshold = n_sigma_inflection * sigma_d2

    sign_change = np.sign(d2[:-1]) != np.sign(d2[1:])

    strong = (np.abs(d2[:-1]) > threshold) & (np.abs(d2[1:]) > threshold)

    return np.where(sign_change & strong)[0] + 1


def find_extrema_and_inflections(x, y, n_sigma_inflection, upper_limit_flux=1):
    minima = []
    maxima = []
    inflections = inflection_points(y, n_sigma_inflection)

    dy = np.diff(y)
    minima = np.where((dy[:-1] < 0) & (dy[1:] > 0))[0] + 1
    maxima = np.where((dy[:-1] > 0) & (dy[1:] < 0))[0] + 1

    minima = [i for i in minima if flux[i] <= upper_limit_flux]
    maxima = [i for i in maxima if flux[i] <= upper_limit_flux]
    inflections = [i for i in inflections if flux[i] <= upper_limit_flux]

    return minima, maxima, inflections


def gaussian_intensity_profile(I_0, lambda_0, sigma, lambda_arr):
    return (1 - I_0) * np.exp(-1 / 2 * ((lambda_arr - lambda_0) / sigma) ** 2)


def find_absorption_systems_cluster(
    observed_wavelengths,
    rest_lines,
    equivalent_widths,
    equivalent_widths_sigma,
    n_sigma=3,
    z_min=0.0,
    z_max=10.0,
    dz=0.001,
    doublet_tol=0.001,
    ew_ratio_tol=0.3,
):
    ew = np.array(equivalent_widths)
    obs = np.array(observed_wavelengths)

    # Remove lines that have significance of less than n_sigma in EW
    obs = obs[ew >= n_sigma * equivalent_widths_sigma]
    ew = ew[ew >= n_sigma * equivalent_widths_sigma]

    rest = np.array(rest_lines.wavelength.values)
    names = np.array(rest_lines.element.values)
    did = np.array(rest_lines.doublet_id.values)
    osc = np.array(rest_lines.oscillator_strength.values)

    # Get rest wavelengths
    ref_wave = dict(zip(names, rest))
    lya_wave = ref_wave["Ly-a"]
    lyb_wave = ref_wave["Ly-b"]
    lyg_wave = ref_wave["Ly-g"]
    civ_first_wave = ref_wave["C IV (1)"]
    civ_second_wave = ref_wave["C IV (2)"]

    # Get standard line oscillator strenghts
    ref_osc = dict(zip(names, osc))
    civ_first_osc = ref_osc["C IV (1)"]
    civ_second_osc = ref_osc["C IV (2)"]

    nobs = len(obs)
    nrest = len(rest)

    # Create a matrix consisting of all of the possible redshifts for all of the lines detected
    redshift_civ_first = (obs[:, None] / civ_first_wave - 1).flatten()
    redshift_civ_second = (obs[:, None] / civ_second_wave - 1).flatten()
    redshift_lya = (obs[:, None] / lya_wave - 1).flatten()
    redshift_lyb = (obs[:, None] / lyb_wave - 1).flatten()
    redshift_lyg = (obs[:, None] / lyg_wave - 1).flatten()

    # Array: System ID, Index C IV (1), Index C IV (2), System Redshift, Observed Wavelength C IV (1), Observed Wavelength C IV (2)
    rows = []
    system_id = 1

    # Identify all potential C IV doublets that fall within the specified dz and EW tolerance
    for i in range(nobs):
        for j in range(nobs):
            if rows != []:
                if any(i == r["CIV_1548_idx"] for r in rows) or any(
                    j == r["CIV_1550_idx"] for r in rows
                ):
                    continue
                else:
                    pass
            if (
                np.abs(redshift_civ_first[i] - redshift_civ_second[j]) <= doublet_tol
                and np.abs(
                    ew[i] / ew[j]
                    - civ_first_osc
                    * civ_first_wave
                    / (civ_second_osc * civ_second_wave)
                )
                <= ew_ratio_tol
            ):
                system_redshift = np.mean(
                    [redshift_civ_first[i], redshift_civ_second[j]]
                )
                row = {
                    "system_id": system_id,
                    "system_redshift": system_redshift,
                    "CIV_1548_wave": obs[i],
                    "CIV_1548_idx": i,
                    "CIV_1550_wave": obs[j],
                    "CIV_1550_idx": j,
                }
                rows.append(row)
                system_id += 1
            else:
                continue

    # Check for line-locked C IVs

    # Array: System ID, Index Lyman-alpha, Index Lyman-beta, Index Lyman-gamma, System Redshift, Observed Wavelength Lyman-alpha, Observed Wavelength Lyman-beta, Observed Wavelength Lyman-gamma

    # Check if there are possible Lyman series systems at the same redshift as the C IV doublet candidates
    for row in rows:
        for i in range(nobs):
            if np.abs(redshift_lya[i] - row["system_redshift"]) <= dz:
                row["LyA_wave"] = obs[i]
                row["LyA_idx"] = i
            if np.abs(redshift_lyb[i] - row["system_redshift"]) <= dz:
                row["LyB_wave"] = obs[i]
                row["LyB_idx"] = i
            if np.abs(redshift_lyg[i] - row["system_redshift"]) <= dz:
                row["LyG_wave"] = obs[i]
                row["LyG_idx"] = i

    columns = [
        "system_id",
        "system_redshift",
        "CIV_1548_wave",
        "CIV_1548_idx",
        "CIV_1550_wave",
        "CIV_1550_idx",
        "LyA_wave",
        "LyA_idx",
        "LyB_wave",
        "LyB_idx",
        "LyG_wave",
        "LyG_idx",
    ]
    system_dataframe = pd.DataFrame(rows, columns=columns)

    # Check if Lyman-series lines intersect with the C IV doublet candidates - then remove the doublet

    return system_dataframe


def determine_optimal_sigma(flux):
    chisq = []
    for sigma in sigma_arr:
        k = 1
        N = len(flux)
        filtered = gaussian_filter(flux, sigma=sigma)
        chisq.append(np.sum((filtered - flux) ** 2 / sigma**2))

    chi_f = scipy.interpolate.interp1d(sigma_arr, chisq, fill_value="extrapolate")
    func = lambda x: chi_f(x) - 1

    x_sol = fsolve(func, x_i)
    return chisq, x_sol


def determine_equivalent_widths(wave, flux, error, x_down, x_up):
    # Local minima points as an absorption system with blends
    sigma_minima_arr = []
    minima_accepted = []
    for i in minima:
        i0 = np.argmin(np.abs(wave - wave[i]))

        try:
            idx = np.where(np.diff(np.sign(flux - (flux[i] + 1) / 2)) != 0)[0]
            left_i = idx[idx < i0][-1]
            right_i = idx[idx >= i0][0]
        except:
            continue

        left_lambda = np.abs(wave[left_i] - wave[i])
        right_lambda = np.abs(wave[right_i] - wave[i])

        # In the blended cases
        for j in minima:
            if left_i >= j and j <= i:
                delta_lambda = np.abs(wave[i] - wave[j])
                f = (1 - np.sqrt(wave[j])) / (1 - wave[i])
                left_lambda = delta_lambda / np.sqrt(-2 * np.log(f))
            if right_i <= j and j >= i:
                delta_lambda = np.abs(wave[i] - wave[j])
                f = (1 - np.sqrt(wave[j])) / (1 - wave[i])
                right_lambda = delta_lambda / np.sqrt(-2 * np.log(f))

        for j in inflections:
            if left_i >= j and j <= i:
                delta_lambda = np.abs(wave[i] - wave[j])
                f = (1 - np.sqrt(wave[j])) / (1 - wave[i])
                left_lambda_inflection = delta_lambda / np.sqrt(-2 * np.log(f))
                if left_lambda_inflection <= left_lambda:
                    left_lambda = left_lambda_inflection
            if right_i <= j and j >= i:
                delta_lambda = np.abs(wave[i] - wave[j])
                f = (1 - np.sqrt(wave[j])) / (1 - wave[i])
                right_lambda_inflection = delta_lambda / np.sqrt(-2 * np.log(f))
                if right_lambda_inflection <= right_lambda:
                    right_lambda = right_lambda_inflection

        fwhm = left_lambda + right_lambda
        sigma = 2.35 * fwhm
        sigma_minima_arr.append(sigma)
        minima_accepted.append(i)

    # Inflection points as an absorption system with blends
    sigma_inflection_arr = []
    inflections_accepted = []
    for i in inflections:
        i0 = np.argmin(np.abs(wave - wave[i]))

        try:
            idx = np.where(np.diff(np.sign(flux - (flux[i] + 1) / 2)) != 0)[0]
            left_i = idx[idx < i0][-1]
            right_i = idx[idx >= i0][0]
        except:
            continue

        left_lambda = np.abs(wave[left_i] - wave[i])
        right_lambda = np.abs(wave[right_i] - wave[i])

        # In the blended cases
        for j in minima:
            if left_i >= j and j <= i:
                delta_lambda = np.abs(wave[i] - wave[j])
                f = (1 - np.sqrt(wave[j])) / (1 - wave[i])
                left_lambda = delta_lambda / np.sqrt(-2 * np.log(f))
            elif right_i <= j and j >= i:
                delta_lambda = np.abs(wave[i] - wave[j])
                f = (1 - np.sqrt(wave[j])) / (1 - wave[i])
                right_lambda = delta_lambda / np.sqrt(-2 * np.log(f))

        for j in inflections:
            if left_i >= j and j <= i:
                delta_lambda = np.abs(wave[i] - wave[j])
                f = (1 - np.sqrt(wave[j])) / (1 - wave[i])
                left_lambda_inflection = delta_lambda / np.sqrt(-2 * np.log(f))
                if left_lambda_inflection <= left_lambda:
                    left_lambda = left_lambda_inflection
            elif right_i <= j and j >= i:
                delta_lambda = np.abs(wave[i] - wave[j])
                f = (1 - np.sqrt(wave[j])) / (1 - wave[i])
                right_lambda_inflection = delta_lambda / np.sqrt(-2 * np.log(f))
                if right_lambda_inflection <= right_lambda:
                    right_lambda = right_lambda_inflection

        fwhm = left_lambda + right_lambda
        sigma = 2.35 * fwhm
        sigma_inflection_arr.append(sigma)
        inflections_accepted.append(i)

    flux_f = scipy.interpolate.interp1d(wave, flux, fill_value="extrapolate")
    error_f = scipy.interpolate.interp1d(wave, error, fill_value="extrapolate")
    delta_lambda_f = scipy.interpolate.interp1d(
        wave, np.diff(wave, prepend=0), fill_value="extrapolate"
    )

    sigma_minima_bounds = [
        np.linspace(
            wave[minima_accepted[i]] - 2.5 / 2.35 * sigma_minima_arr[i],
            wave[minima_accepted[i]] + 2.5 / 2.35 * sigma_minima_arr[i],
            100,
        )
        for i in range(len(sigma_minima_arr))
    ]
    sigma_inflection_bounds = [
        np.linspace(
            wave[inflections_accepted[i]] - 2.5 / 2.35 * sigma_inflection_arr[i],
            wave[inflections_accepted[i]] + 2.5 / 2.35 * sigma_inflection_arr[i],
            100,
        )
        for i in range(len(sigma_inflection_arr))
    ]

    EW_arr_minima = [
        scipy.integrate.trapz(
            (1 - flux_f(sigma_minima_bounds[i]))
            * delta_lambda_f(sigma_minima_bounds[i]),
            sigma_minima_bounds[i],
        )
        for i in range(len(sigma_minima_arr))
    ]
    EW_arr_inflection = [
        scipy.integrate.trapz(
            (1 - flux_f(sigma_inflection_bounds[i]))
            * delta_lambda_f(sigma_inflection_bounds[i]),
            sigma_inflection_bounds[i],
        )
        for i in range(len(sigma_inflection_arr))
    ]

    EW_sigma_minima = np.sqrt(
        [
            scipy.integrate.trapz(
                (
                    error_f(sigma_minima_bounds[i])
                    * delta_lambda_f(sigma_minima_bounds[i])
                )
                ** 2,
                sigma_minima_bounds[i],
            )
            for i in range(len(sigma_minima_arr))
        ]
    )
    EW_sigma_inflection = np.sqrt(
        [
            scipy.integrate.trapz(
                (
                    error_f(sigma_inflection_bounds[i])
                    * delta_lambda_f(sigma_inflection_bounds[i])
                )
                ** 2,
                sigma_inflection_bounds[i],
            )
            for i in range(len(sigma_inflection_arr))
        ]
    )

    return (
        EW_arr_minima,
        EW_arr_inflection,
        EW_sigma_minima,
        EW_sigma_inflection,
        sigma_minima_arr,
        sigma_inflection_arr,
        minima_accepted,
        inflections_accepted,
    )


def optical_depth_0(N, f, lambda_0, b):
    return 0.7580 * (N / 1e13) * (f / 0.4164) * (lambda_0 / 1215.7) * (10 / b)


# Numerical inversion of the Equation 9.27 from Daigne, obtained with Mathematica
def column_density(EW, b, lambda_0, tau_0, gamma):
    c = 3e8
    if tau_0 <= 1.25393:
        return (6.40543 * 10**30 * b * c * EW) / (
            f * (1.70003 * 10**16 * b - 3.39106 * 10**15 * c * EW) * lambda_0
        )
    else:
        return (
            4.73481
            * 10**15
            * b**2
            * np.lambertw(
                0.0977666
                * np.exp((0.25 * c**2 * EW) / b**2 + (0.176864 * gamma * lambda_0) / b)
                * gamma
                * lambda_0
            )
            / b
        ) / (f * gamma * lambda_0**2)


def plot_lines(x, y, x_low, x_high):
    xlim = (x_low, x_high)

    transitions = systems["element"].unique()

    cmap = colormaps["jet"]
    transition_colors = {
        transition: cmap(i / max(len(transitions) - 1, 1))
        for i, transition in enumerate(transitions)
    }

    fig, ax = plt.subplots(figsize=(7.2, 3.2))

    ax.step(x, y, color="black", lw=1.0)

    for obs, label in zip(
        systems["observed_wavelength"].values, systems["element"].values
    ):
        if xlim[0] <= obs <= xlim[1]:

            color = transition_colors[label]

            ax.axvline(
                obs,
                ymin=0.96,
                ymax=1.0,
                color=color,
                lw=0.75,
                clip_on=False,
            )

    legend_handles = [
        Line2D([0], [0], color=transition_colors[transition], lw=2, label=transition)
        for transition in transitions
        if any(
            xlim[0] <= obs <= xlim[1]
            for obs, label in zip(systems["observed_wavelength"], systems["element"])
            if label == transition
        )
    ]

    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=4,
        fontsize=8,
        frameon=False,
    )

    ax.set(
        xlim=xlim,
        ylim=(-0.1, 1.1),
        xlabel=r"Observed wavelength [$\mathrm{\AA}$]",
        ylabel=r"Normalized flux",
    )

    ax.margins(x=0)
    fig.tight_layout()
    plt.savefig("spectrum.pdf")


def plot_lines_rejected(
    x,
    y,
    lines,
    equivalent_widths,
    equivalent_widths_sigma,
    n_sigma,
    x_low,
    x_high,
    y_low,
    y_high,
):
    plt.plot(x, y, c="k", lw=1)
    for i in range(len(lines)):
        if equivalent_widths[i] <= n_sigma * equivalent_widths_sigma[i]:
            plt.axvline(wave[lines[i]], c="tab:red", lw=0.8, ls=":")
        else:
            plt.axvline(wave[lines[i]], c="tab:green", lw=0.8, ls=":")

    plt.xlim(x_low, x_high)
    plt.ylim(y_low, y_high)
    plt.tight_layout()
    plt.savefig("rejected.pdf")


flux = (flux / cont)[wave >= x_down][wave[wave >= x_down] <= x_up]
rms2 = (rms2 / cont)[wave >= x_down][wave[wave >= x_down] <= x_up]
cont = cont[wave >= x_down][wave[wave >= x_down] <= x_up]
wave = wave[wave >= x_down][wave[wave >= x_down] <= x_up]

if optimal:
    chisq_arr, x_sol = determine_optimal_sigma(flux)
else:
    x_sol = smoothing_not_optimal

filtered_best_fit = gaussian_filter(flux, sigma=x_sol)
flux_f = scipy.interpolate.interp1d(wave, filtered_best_fit, fill_value=1)

minima, maxima, inflections = find_extrema_and_inflections(
    wave, filtered_best_fit, upper_limit_flux
)
tau_0 = -np.log(filtered_best_fit[minima])
(
    EW_arr_minima,
    EW_arr_inflection,
    EW_sigma_minima,
    EW_sigma_inflection,
    sigma_minima_arr,
    sigma_inflection_arr,
    minima_accepted,
    inflections_accepted,
) = determine_equivalent_widths(wave, filtered_best_fit, np.sqrt(rms2), x_down, x_up)
print(sigma_minima_arr)

# systems = find_absorption_systems_cluster(
#    wave[minima_accepted], standard_lines, EW_arr_minima, EW_sigma_minima, n_sigma=n_sigma,
#    z_min=z_min, z_max=z_max, dz=dz,
#    doublet_tol=doublet_tol, ew_ratio_tol=ew_ratio_tol
# )

plot_lines_rejected(
    wave,
    filtered_best_fit,
    minima_accepted,
    EW_arr_minima,
    EW_sigma_minima,
    n_sigma,
    4700,
    4900,
    -0.1,
    1.1,
)
