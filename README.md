# Tower Selection

Site selection for LTE network buildout. The code decides which candidate sites to build, and in which year, by combining radio interference with the net present value (NPV) of each site.

## How it works

1. Join candidate sites to demand by grid bin, and convert hourly usage to required throughput.
2. Estimate received signal strength and signal-to-interference-plus-noise ratio (SINR) from path loss.
3. Compute NPV by site type for build years 2021 to 2030, using capex, opex, traffic growth and a 15% discount rate. Assign each site its first viable build year.
4. Within each build year, evaluate candidates against the sites already selected. Where coverage overlaps, recompute SINR with the combined signal and drop bins below -7 dB.
5. Reject candidates that push any site's NPV to zero or below, or that degrade SINR in their strongest bins beyond a set limit.

## Files

| File | Contents |
| --- | --- |
| `site_selection.py` | pandas and NumPy version of the selection algorithm |
| `ssa_rapids.ipynb` | Experiment moving data loading and joins to the GPU with RAPIDS cuDF |

## Related work

- [Site_Planning](https://github.com/mdnorris/Site_Planning): the fuller version, with county segments and more than one site type
- [RF_Analysis](https://github.com/mdnorris/RF_Analysis): earlier development versions

## Status

This is archived research code from 2020. The input files (`site_daily_small.csv`, `bin_hourly.csv`, `npv.csv` and `lte_assumptions.csv`) are not included, so it does not run as is. It is shared to show the method.

**Stack:** Python, pandas, NumPy, RAPIDS cuDF
