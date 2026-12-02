# E-OBS chunk probe (2026-12-02)

Question: does reading E-OBS v31.0e from P: at the catalog's 100x100x100 dask chunks over-read compared with the store's encoded chunking (1 x 465 x 705, one day of the European grid per chunk)?

Method: `get_rasterdataset("eobs", variables=["precip"])` from `deltares_data_pdrive.yml`, Ruhr bbox (6.825, 50.925, 8.617, 51.525) with buffer 2, 2019-01-01..2020-12-31, synchronous dask, 1 MiB HDF5 chunk cache, one process per mode, encoded first (cold).

| Mode | chunks | Time | Process read bytes |
|---|---|---|---|
| encoded | `{}` | 24.4 s | 0.05 GB |
| catalog | 100x100x100 | 14.8 s | 0.05 GB |

Outputs identical (`xarray.Dataset.identical`). No over-read; the time difference reflects run order.

The slow Ruhr WF1 E-OBS store (2026-11-29, 1.03b, 51 min, benchmark io_in 27 GB) spent 14:43-15:07 reading the ERA5 temperature/PET companion from P: (the same ~24 min the ERA5 store takes for 17 years), then orography, regridding and basin-cell steps until 15:34. E-OBS rainfall is not the cost. The 27 GB io_in figure is unexplained.
