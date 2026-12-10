# ProFSea <img width="100" alt="logo" src="https://github.com/user-attachments/assets/cba78630-9965-4b66-8be1-065ae975229e" />

[![tests](https://img.shields.io/github/actions/workflow/status/MetOffice/ProFSea-tool/pytest.yml?branch=main&label=Tests&logo=github&logoColor=white)](https://github.com/MetOffice/ProFSea-tool/actions/workflows/pytest.yml) [![lint](https://img.shields.io/github/actions/workflow/status/MetOffice/ProFSea-tool/ruff.yml?branch=main&label=Linting)](https://github.com/MetOffice/ProFSea-tool/actions/workflows/ruff.yml) [![docs](https://img.shields.io/github/actions/workflow/status/MetOffice/ProFSea-tool/deploy-docs.yml?branch=main&label=Documentation)](https://github.com/MetOffice/ProFSea-tool/actions/workflows/deploy-docs.yml) [![ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json&label=Code%20style)](https://github.com/astral-sh/ruff)

The Met Office Projecting Future Sea Level (ProFSea, pronounced “pro-fe-see”) tool is a sea level rise simulator that draws on statistical emulations of physical modelling experiments and multiple lines of evidence from the IPCC and wider literature. It's modular, self-contained and easy to set up. Simply provide anomalies in global mean surface temperature and either ocean heat content or thermosteric sea level change, choose your baseline period and simulation years, and you're good to go!

We simulate sea level change contributions from:

- Antarctic Ice Sheet 🧊
- Greenland Ice Sheet 🧊
- Glacier melt 🏔️
- Thermal expansion 🌡️
- Landwater storage ⛰️

ProFSea can calculate projections of both global mean sea level rise and spatially-resolved sea level change fields:

<p align="center">
  <img width="480" height="273" alt="output" src="https://github.com/user-attachments/assets/82122190-1566-4386-b558-da32b4bee7e7" />
</p>

## Installation

ProFSea requires Python 3.12 or later. Install it from [PyPI](https://pypi.org/project/profsea/) with pip, ideally into a fresh virtual or conda environment:

```bash
python -m venv profsea-env
source profsea-env/bin/activate
pip install profsea
```

To work on ProFSea itself, install it from source in editable mode instead; see the [development guide](https://metoffice.github.io/ProFSea-tool/development_guide.html).

## Documentation
ProFSea's documentation, including guidance on installation and use, can be found here: [ProFSea documentation](https://metoffice.github.io/ProFSea-tool/index.html).

## Developments
Ongoing developments include:
- [x] 🛠️ Updates to sea level components based on the latest evidence in the literature
- [ ] 🛠️ Observational constraints to projection ensembles

## UK Climate Projections 2018 (UKCP18) and UK Climate Information (UKCI)
ProFSea v3.0.0 and later versions retain the methodologies underpinning the UKCP18 sea level projections, although subsequent improvements may lead to slight differences in the results. For full replication of the original UKCP18 methodology, please refer to v1.0.0 or v2.0.0. The latest version does not yet fully incorporate the methodologies being developed under UKCI. 

## Contributing to ProFSea
If you wish to contribute to ProFSea, please refer to the ProFSea Contributor License Agreement (CLA).

## Licence
ProFSea is licensed under the [BSD 3-Clause License](https://github.com/MetOffice/ProFSea-tool/blob/main/LICENSE).

## Acknowledgements
This work has built on the original publication of ProFSea v1.0.0, which was supported by the UK Research & Innovation (UKRI) Strategic Priorities Fund UK Climate Resilience programme. The programme was co-delivered by the Met Office and NERC on behalf of UKRI partners AHRC, EPSRC and ESRC. Further development of the tool has been supported by the Met Office Hadley Centre Climate Programme, funded by DSIT.



If you have any queries about this tool please contact: enquiries@metoffice.gov.uk

<h5 align="center">
<img src="https://www.metoffice.gov.uk/binaries/content/gallery/metofficegovuk/images/about-us/website/mo_master_black_mono_for_light_backg_rbg.png" width="200" alt="Met Office"> <br>
&copy; British Crown Copyright 2026, Met Office
</h5>
