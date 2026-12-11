# Publishing this package on GitHub and Zenodo

## Recommended route

1. Create a public GitHub repository and upload the contents of this release folder (not the outer ZIP only).
2. Before publication, choose a license and replace the placeholders in `CITATION.cff` / `.zenodo.json` if desired.
3. In Zenodo, connect your GitHub account, sync repositories, and enable the repository.
4. Create a GitHub release such as `v1.0.0`. Once the repository is enabled in Zenodo, new releases are ingested and archived automatically.
5. Alternatively, create a new Zenodo software upload directly, upload `wind_forecasting_reproducibility_v1.0.zip`, fill in the metadata, and publish.
6. Zenodo assigns a DOI when the record is published. If the DOI is needed before publication, reserve it in the draft record first.
7. Replace `[REPOSITORY DOI/URL]` in the manuscript Data Availability statement with the final DOI URL.

## Recommended repository title

`wind-power-forecast-selective-use`

## Recommended GitHub release tag

`v1.0.0`

## Files intentionally excluded

- confidential source-site raw SCADA workbook;
- large prepared copies of public SCADA files;
- local virtual environments, temporary outputs and user-specific file paths.

Raw external data should be obtained from the public DOI links listed in `THIRD_PARTY_DATA.md`.
