# GEDI calibration

A local [pysepal](https://github.com/openforis/pysepal) app that calibrates GEDI with field plots, as Bullock et al.
(2023) describe, and maps the resulting biomass from OlmoEarth embeddings. It follows SEPAL's Regression recipe with a
*GEDI calibrated with field plots* training data set, with two differences: it reads GEDI L2A/L2B **Version 3** from
NASA, and it maps from OlmoEarth v1.3 embeddings.

## Running it

```bash
conda env create -f sepal_environment.yml     # or: pip install -e .
conda activate gedi-calibration
./run_solara.sh                               # http://localhost:8765
```

The app uses neither Earth Engine nor a SEPAL login. It reads and writes your own disk:

- caches and outputs go under `~/module_results/gedi_calibration/`, or under `$GEDI_CALIBRATION_WORK` if that is set;
- your Earthdata login, entered once in the app, is saved to `~/.netrc`.

### In a SEPAL sandbox

Copy the folder into a running sandbox, then, in a SEPAL terminal, install it into its own kernel:

```bash
scp -r gedi-calibration-app <username>+<instance-name>@sepal.io:~/      # from your computer

cd ~/gedi-calibration-app                     # the folder holding pyproject.toml
python3 -m venv ~/venvs/gedi-calibration
~/venvs/gedi-calibration/bin/pip install -e . ipykernel
~/venvs/gedi-calibration/bin/python -m ipykernel install --user --name gedi-calibration --display-name 'GEDI calibration'
```

Open `ui.ipynb` in JupyterLab with the *GEDI calibration* kernel and run its cell. The app renders in the notebook.

### Extracting shots next to NASA's archive

GEDI L2A, L2B and L4A are stored in AWS `us-west-2`. Read from elsewhere, an extraction makes thousands of small
requests across the world and takes hours. On a machine in `us-west-2` it reads NASA's S3 buckets directly. The
`gedi-shots` command runs the extraction there and copies the shots through a bucket of your own to wherever the app
runs:

1. Launch an EC2 instance in `us-west-2`: Ubuntu 24.04, 8 vCPUs or more (`c7i.2xlarge`), 50 GB of disk, with an
   instance role that may write to your bucket. Then on the instance:

   ```bash
   sudo apt-get update && sudo apt-get install -y python3-venv
   python3 -m venv ~/venv && ~/venv/bin/pip install -e ~/gedi-calibration-app    # the folder copied there
   echo 'machine urs.earthdata.nasa.gov login <user> password <password>' > ~/.netrc && chmod 600 ~/.netrc
   ~/venv/bin/gedi-shots run --plots plots.csv --country LAO --direct-access
   ~/venv/bin/gedi-shots push s3://<bucket>/gedi-shots
   ```

   Give `run` the same plots, region and products as the app (L4A on, L2B off by default, `--l2b` and `--no-l4a` to
   change that), so it fills the caches the app looks in. Rerunning it reads only the granules not yet cached.
2. In SEPAL, with AWS credentials that may read the bucket (`~/.aws/credentials`, or none for a public one), enter
   `s3://<bucket>/gedi-shots` under **GEDI shots** in the app and click **Pull shots**, ticking **Public bucket** for
   a public one. Setting `GEDI_SHOT_STORE` presets the address. Or, from a terminal:

   ```bash
   ~/venvs/gedi-calibration/bin/pip install -e ~/gedi-calibration-app                 # once, for gedi-shots
   ~/venvs/gedi-calibration/bin/gedi-shots pull s3://<bucket>/gedi-shots
   ```

   Load the same plots and region in the app, then go on to **Calibration**: it reads the pulled shots, without an
   extraction. Clicking **Extract** reads only granules missing from them. **Footprints** still reads the heights
   of the shots drawn over HTTPS, a few small requests per sampled granule.

`push` and `pull` copy only the granule files missing or changed at the other end, and accept any fsspec location in
place of `s3://`.

## Steps

The right panel holds one section per step. Changing a setting clears every result computed from it.

1. **Plots.** A CSV of field plots, chosen in the SEPAL workspace or uploaded from the computer with **Upload CSV**.
   The app guesses the columns for longitude, latitude, biomass (Mg/ha), year and plot id. The region is a country,
   optionally one first-level unit, or a vector file. **Load test data** loads `data/synthetic_paraguay_nfi_plots.csv` over Paraguay in one click.
   Uploads are kept under `uploads/` in the work folder, and **Clear outputs** in Storage deletes them. For an
   NFI whose plots are clusters of subplots, give one row per subplot at its own position, with a **group** column
   naming its plot: subplots of one plot are then withheld together in cross-validation, so neighbours do not score
   each other.
2. **GEDI shots.** Reads only what the method uses, in two passes, and caches each granule read, so a cancelled
   extraction resumes where it stopped:
   - for calibration, every field of the shots within 1 km of a plot, from the granules whose track passes near one
     (about 800 of Paraguay's 2,600 L2A granules for the test plots), reading per beam the latitudes and then only
     the rows near a plot;
   - for footprints, the coordinates and quality fields, without heights, of every shot in the region from a sample
     of granules spread over the years (100 by default).

   The quality filters apply when shots are loaded, so changing them needs no new extraction. Loading other plots
   reads the granules near them.
3. **Calibration.** Pairs each plot with the nearest suitable shot and fits the model. By default a shot pairs with
   one plot at most: where it is the nearest for several, the closest plot takes it and the others their next nearest.
   **Find best model** then compares every form of one to three GEDI metrics, each untransformed, square rooted or
   logged, by grouped CV-RMSE on the same pairs. It suggests the simplest form passing the screening rules within one
   standard error of the best, gives its error under nested cross-validation, and **Use** refits a form to the pairs.
   **Diagnostics**, in the drawer,
   shows the coefficients against Bullock's, R² on both scales, CV-RMSE and the screening rules. **Figures**
   follows Bullock et al.'s: cross-validated predictions against the plots beside GEDI L4A's, predicted biomass over
   the footprints beside L4A's, the plots over footprint biomass in 6 km cells, and the top-height distributions of the
   paired shots and the region with a Kolmogorov-Smirnov test; **Save figures** writes them as PNGs.
4. **Footprints.** Draws clusters of shots from the sampled granules, reads their heights from NASA and values them
   with the model. Each cluster is one year within one 2.56 km OlmoEarth chunk, so reading its embeddings costs one
   download.
5. **Map.** Trains a random forest from embeddings to footprint biomass, validated by withholding 10 km blocks, then
   predicts the box you set, which can be the current map view. One prediction covers at most 2,500 km².
6. **Area estimates.** Hunka et al.'s (2025) geostatistical model, an alternative to steps 2-5 that needs only the
   plots and region. The square root of the plots' biomass is fitted to covariate maps, ESA CCI Biomass v7 (2005-2012, 2015-2024) or GEDI L4B 1 km gridded biomass (2019-2023, read with the Earthdata login), and GLAD's
   GEDI-Landsat forest height 2019 by default, with the intercept and each coefficient varying in space as Matérn
   fields, by R-INLA. `component/scripts/gmb.R` follows Hunka & May's notebooks for Mexico
   ([doi:10.5281/zenodo.14003423](https://doi.org/10.5281/zenodo.14003423), Apache 2.0). A share of the plots is held
   out to score the model. Each area's mean biomass, with its SD and 95% interval, comes from posterior samples over a
   grid inside it (1 km by default), in forest where a mask is given; maps of the grid's mean and SD are written too.
   The section offers to install R-INLA, `fmesher` and `sn` into the user's R library (a few minutes) when they are
   missing. Covariates must be made independently of the plots, so the map of step 5 must not be one.
7. **Export.** Writes pairs, footprints (GeoPackage and CSV) and the settings and diagnostics. The footprints CSV's
   `x`, `y` and `value` columns load into SEPAL as training points.

**Storage**, in the menu, shows what the app keeps under its work folder and clears it by kind. Caches hold public
data (GEDI shots, covariate crops, boundaries) and only save time; **Clear outputs** deletes the files derived from the
plots (pairs, footprints, maps, area estimates and the area model's inputs), as between users of one account, and
leaves other files in the output folder alone.

## Code

| Path | Contents |
|---|---|
| `app.py` | Entry point: the MapApp shell. |
| `component/scripts/` | The science, with no UI: GEDI reading, pairing, OLS fit, footprints, embeddings, map. `pipeline.py` runs the steps on immutable requests. `geostatistics.py`, `covariates.py` and `gmb.R` are the geostatistical model. `extract.py` is the `gedi-shots` command, `shot_store.py` its push and pull. |
| `component/tile/` | One component per section, plus the diagnostics and about dialogs. |
| `component/model/state_manager.py` | Reactive app state. |
| `component/message/en/app.json` | Every user-facing string. |

```bash
pip install -e '.[dev]'
pytest
```

## Licences and limits

- **OlmoEarth embeddings** are under the OlmoEarth Artifact License: no military or extractive uses, and Ai2 must be
  credited. Maps made from them must pass those restrictions on.
- **Same forest patch** approximates Bullock's national forest mask with Hansen tree cover in 2000 (30% by default)
  less earlier loss, or with the forest mask when one is given, read within 500 m beyond the pairing distance of each
  plot: a patch joined only farther out counts as two. A plot outside forest pairs with a shot in its own patch of
  non-forest, so zero-biomass plots on cleared land keep their pairs; Bullock's own rule covers forest patches.
- **Not implemented:** CODED degradation, and Bullock's hybrid estimator of area means with standard errors (step 6
  gives model-based ones instead).
- **Regions** by country and first-level unit come from Natural Earth 1:10m, de facto boundaries simplified for
  mapping; give a region file for official ones.
- **ESA CCI Biomass** is read from CEDA (`dap.ceda.ac.uk`); where that cannot be reached, give a biomass map of your
  own. CCI data must credit the ESA Climate Change Initiative BIOMASS project.
- **Map display:** the map is shown as one image overlay rather than through a tile server, which is why one prediction
  is limited in size.
