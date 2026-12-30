# Estimating rain and motion from microwave links

A commercial microwave link (CML) measures signal loss along a path. A single
reading gives little information about where rain fell along that path.
`cml_rainfall.NonlinearRainEstimator` uses four consecutive frames to fit
one moving rain pattern. It then lets the four maps depart from that pattern
while keeping the fitted motion and intensity change fixed.

## What enters a fit

Let $t$ be the issue time in minutes. The four completed five-minute
intervals end at $t-15$, $t-10$, $t-5$ and $t$. Index them by
$j=-3,-2,-1,0$. Each map represents a five-minute mean rain rate in mm/h.

* Supply corrected rain attenuation in dB, oldest first, as `(4, links)` or
  `(windows, 4, links)`. Remove baseline and other losses, including wet-antenna
  effects, using information available by $t$. Signed errors around zero are
  allowed. For missing readings, omit the affected links from the entire
  window and its geometry. A zero counts as an observation.
* Use projected coordinates in km. Each axis has 30 increasing nodes at 1 km
  spacing. Arrays use row $y$, column $x$, with $x$ varying fastest when
  flattened. Link endpoints have shape `(links, 2, 2)` in $(x,y)$ order.
* Keep one link order throughout. Supply positive power-law coefficients
  $a_i,b_i$ appropriate to each link's frequency and polarization and a
  positive working standard deviation $\sigma_i$ in dB for its errors.
  Each may be a scalar or a vector.

## Predicting what a link measures

Let $r_X$ interpolate the nodal values of map $X$ bilinearly. Let $p_i(s)$
be the point a fraction $s$ along link $i$. Both stages integrate the
**local** specific attenuation $a_i r^{b_i}$ in dB/km. For $m$ links and
observed losses $y_{ji}$, define the predicted loss and weighted error

$$
\mathcal H_i(X)=a_i L_i\int_0^1 r_X(p_i(s))^{b_i}\,ds,
\qquad
E_j(X)=\sum_{i=1}^m
\left(\frac{\mathcal H_i(X)-y_{ji}}{\sigma_i}\right)^2.
$$

`AttenuationOperator` uses the projected endpoint distance for $L_i$ in km
unless `length_km` supplies a physical length. It splits the path at grid
lines and uses six Gauss–Legendre points per segment by default. Beyond the
reported grid, each coordinate clamps to the nearest boundary. The integral
is numerical. Increasing `order` checks its accuracy. If rain varies within a
five-minute interval, the loss computed from its mean field can differ
from the mean of the losses.

For a 2 km link with $a=0.4$ and $b=1.25$, uniform rain at 3 mm/h gives
3.159 dB. A linear ramp from 1 to 5 mm/h has the same mean and gives
3.234 dB. Reversing the ramp leaves the loss unchanged.

## Stage 1 · Fit a moving pattern

On an $n\times n$ grid, $S_n$ smooths nonnegative coefficients with a
Gaussian of standard deviation 1.25 km along each axis. Each kernel row
sums to one. $P_n$ crops the central $30\times30$ nodes. Translation
$B_v r(p)=r(p-v)$ uses bilinear interpolation and zero values at nodes
outside the padded grid.

The latest interval anchors the pattern $S_{54}u$. One displacement
$d=(d_x,d_y)$ in km and one dimensionless log gain $g$ describe each
five-minute step. The first stage fits all four frames by minimizing

$$
J_1(u,d,g)=\frac{1}{4m}\sum_{j=-3}^{0}
E_j\!\left(P_{54}\left(e^{jg} B_{jd} S_{54}u\right)\right),
$$

subject to $u\geq0$, $|d_x|,|d_y|\leq1.5$ and $|g|\leq0.06$.
Each earlier frame uses one direct shift from the anchor.
`fit.motion_per_5min` stores $(d_x,d_y,g)$. Velocity in km/h is $12d$,
and the intensity multiplier is $e^g$ per step.

## Stage 2 · Refine the four maps

Fix the fitted parameters and write $F=e^{\hat g}B_{\hat d}$. To initialize
each frame, shift and scale the fitted **coefficients** by $j\hat d$ and
$e^{j\hat g}$, then crop to $42\times42$. Each frame now has its own
coefficients $z_j\geq0$ and field $R_j=S_{42}z_j$. Minimize

$$
J_2=\frac{1}{4m}\left[
\sum_{j=-3}^{0}E_j(P_{42}R_j)
+\frac{1}{q^2}\sum_{j=-3}^{-1}
\left\lVert R_{j+1}-F R_j\right\rVert_2^2\right].
$$

The second sum penalizes departures from the moving pattern across **all**
padded nodes. Its working scale is $q=0.85$ mm/h per step. The padding
allows rain just outside the reported area to move into it.
`fit.fields_mm_h` holds the four cropped maps. The last is
`fit.current_mm_h`.

## Forecasting the next half hour

Starting with the final refined field, apply $F$ six times. Keep the full
$42\times42$ field between steps and crop each output for reporting.
Repeated bilinear interpolation can give a different result from one large
shift. The rates and accumulated depth from this issue are

$$
\widehat X_h=P_{42}F^h R_0,\quad h=0,\ldots,6,
\qquad
\widehat D_{30}=\frac{5}{60}\sum_{h=1}^{6}\widehat X_h.
$$

`fit.forecast_mm_h` has shape `(windows, 7, 30, 30)`. Index 0 is the current
estimate. Index 6 covers minutes 25 through 30 after issue.
`fit.forecast_depth_mm` has shape `(windows, 30, 30)` and sums the six future
intervals in mm. For example, rates of 0, 0, 12, 12, 0 and 0 mm/h give
2 mm over the half hour.

At the next issue, drop the oldest frame, append the newly completed one
and refit both stages. Earlier maps in that new fit use later observations.
For online evaluation, save each estimate and its six forecasts as issued.

## Numerical choices and limits

For initialization only, the solver converts the latest nonlinear readings
to rates using $\operatorname{sign}(y_{0i})(|y_{0i}|/(a_iL_i))^{1/b_i}$.
A Gaussian process maps these rates to the grid using a squared-exponential
covariance with standard deviation 3 mm/h, length scale 2.5 km and noise
standard deviation 0.2 mm/h. The solver clips this estimate at zero and
pads it with zeros to initialize the coefficients.

The default `FitBudget` sets finite update counts.

* Stage 1 starts at zero log gain with displacements $(0,0)$ and
  $\pm(0.2140504879319293,0.3356626722959981)$ km. Each start gets 640
  accelerated projected gradient steps in blocks of 40. A bounded, damped
  Gauss–Newton update of motion and gain follows each block. The solver
  selects the start with the smallest final $J_1$.
* Stage 2 gets 320 accelerated projected gradient steps in blocks of 40.
  Both stages discard blocks that increase their objective. For nonlinear
  readings, the initial step uses the slope at 1 mm/h, and rejection halves
  the step multiplier. The gradient uses a minimum rate of $10^{-6}$ mm/h
  when evaluating the power-law slope. Predictions preserve exact zeros.

Inspect `fit.diagnostics` for `anchor_losses_by_start`, `physical_loss` and
`projected_state_gradient_rms`. The solver returns point estimates without
guarantees of global optimality or calibrated uncertainty. Different maps
and motions can fit the same readings. The fitted displacement and gain
describe pattern evolution. Inferring wind or physical storm growth would
require independent evidence.

## Linear analysis and comparison fits

`radio.H` on an `AttenuationOperator` is the dimensionless matrix of path
means, $(HX)_i=\int_0^1 r_X(p_i(s))\,ds$ in mm/h. At uniform rain $c>0$,
the derivative of $\mathcal H_i$ is $a_iL_i b_i c^{b_i-1}H_i$. Thus the
null space of $H$ describes first-order ambiguity there. The ramp example
shows why finite changes can still alter attenuation.

* `LocalRainEstimator` fits path means in mm/h. When every $b_i=1$, dividing
  readings and standard deviations by $a_iL_i$ gives this fit exactly.
* `mean_power=True` in `NonlinearRainEstimator` uses $a_iL_i(HX)_i^{b_i}$
  in both stages while keeping dB residuals.
* `fit(..., mode="stationary")` fixes displacement at zero and fits gain.
  `fit_current(...)` fits only the latest frame with 960 default updates and
  holds that field through all forecast steps.
