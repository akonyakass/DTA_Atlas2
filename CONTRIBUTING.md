# Working together

Create a separate branch for each hypothesis. From a clean clone:

```bash
git switch main
git pull origin main
git switch -c hypothesis-2  # use hypothesis-3 for the other student
# Add your code, results, and documentation in your hypothesis folder.
git add hypotheses/hypothesis-2
git commit -m "Add hypothesis 2 analysis"
git push -u origin hypothesis-2
```

Open a pull request on GitHub, describe the experiment and validation, and ask a teammate to review it before merging. Pull the updated `main` before starting further work. The repository owner must invite each student as a collaborator before they can push branches; alternatively, students can fork the repository and submit pull requests.

For each hypothesis document its question, data source and splits, baselines, model and training details, metrics, results, limitations, and reproducible commands. The final team report should describe the full experimental setup and honest discussion. Never commit credentials, environment folders, model caches, or restricted data.
