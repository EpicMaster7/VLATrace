# Publish VLATrace on GitHub

The complete project source and original evaluation evidence are included in this folder. The GitHub connection available in the earlier ChatGPT session could read and change existing repositories but could not create a new one. Therefore this package was prepared and tested locally; **it has not been published to GitHub yet**.

## Publish with GitHub Desktop (no terminal)

1. Extract this ZIP. The folder will be named `VLATrace`.
2. Install/open **GitHub Desktop**, sign in as `EpicMaster7`.
3. Choose **File → Add Local Repository**, and select the extracted `VLATrace` folder. If prompted, choose **Create a Repository Here**.
4. Commit the files with message `Initial VLATrace capstone release`.
5. Click **Publish repository**. Choose `VLATrace` as the repository name and decide whether to keep it private or public.

## Publish with Terminal

1. Create an **empty** repository at https://github.com/new named `VLATrace` under `EpicMaster7`. If you want to showcase the project to recruiters, choose **Public**. Do not initialize the repository with a README, .gitignore or license since those are in this folder.
2. Open Terminal, navigate into the extracted `VLATrace` folder, then run:

```bash
git init
git add .
git commit -m "Initial VLATrace capstone release"
git branch -M main
git remote add origin https://github.com/EpicMaster7/VLATrace.git
git push -u origin main
```

GitHub may prompt for sign-in or credentials. If GitHub Desktop is already authenticated, that is usually easier.

## Verify

Visit `https://github.com/EpicMaster7/VLATrace` after publishing. Confirm the directories `app/`, `learned_vla/`, `real_vla/`, `colab/`, `comparison/`, `demos/`, `datasets/` and `tests/` exist, and that the README shows the actual debugger screenshot.

For correctness, before publishing run `python scripts/validate_repository.py` and `python -m pytest -q` in the project root. These passed in the packaging environment with 20 tests. The offline HTML demo is `demos/real_failure_comparison.html`; download it from GitHub and open locally to use it.

## Data size

The project includes compressed source LeRobot recordings for reproducibility, an approximately 17 MB standalone HTML demo, and smaller visualization assets. This is intentionally larger than a code-only library. Every individual file is below GitHub's standard 100 MB hard limit. No SmolVLA pretrained weights or third-party code repositories are bundled.
