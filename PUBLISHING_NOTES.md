# One-Step Publishing Checklist (Pending Author Approval)

Nothing in this repository has been published publicly yet. When Rohan approves publication:

1. Create public GitHub repository (e.g., `github.com/<user>/michigan-residential-solar-paper`) and push the contents of `code_release/`.
2. Enable Zenodo GitHub integration and cut release tag `v1.0.0` (`.zenodo.json` and `CITATION.cff` will auto-populate Zenodo metadata and mint a permanent DOI).
3. Update the following two locations before camera-ready submission:
   - **Manuscript Section VII (Code and Data Availability):** replace `(link provided upon acceptance; anonymized link provided to reviewers)` with the live GitHub URL and Zenodo DOI badge/URL.
   - **`CITATION.cff`:** add `repository-code: "<GitHub URL>"` and `doi: "<Zenodo DOI>"`.
   - (If submitting to a double-blind venue, create an Anonymous GitHub mirror link for reviewers.)
