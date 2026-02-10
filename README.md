# CSIRO Image2Biomass — Submission-grade Project

## Folder structure

```
csiro_image2biomass_project/
  app.py
  requirements.txt
  weights/
  notebooks/
    01_train_two_stage_oof_pipeline.ipynb
    02_inference_submission_offline.ipynb
  src/
    __init__.py
    inference.py
    models.py
    transforms.py
  .streamlit/
    config.toml
```

## Streamlit

Assets
- checkpoints: `./weights/` (`aux_fold*.pth`, `main_fold*.pth`)
- optional: upload a zip containing the checkpoints

Commands

```
pip install -r requirements.txt
streamlit run app.py
```
