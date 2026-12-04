# Offense vs. Defense: Forecasting NCAA Tournament Winners

<a href="https://colab.research.google.com/github/codeKrantz/AI-2010-FINAL-Project/blob/main/NCAA_Tournament_Prediction.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

Final project for **AI 2010** at Iowa State University.

**Question:** Do a team's *offensive* or *defensive* regular-season stats better forecast who wins a men's NCAA Division I tournament game?

The project builds offensive and defensive Four Factors profiles for every team, then compares logistic regression models on 1,385 tournament games (2003–2025) using leave-one-season-out testing. A final section compares the models against a generative AI (LLM) forecaster.

---

## Key results

All numbers are out-of-sample: every game is predicted by a model that never saw that season.

| Model | Features | Brier ↓ | Accuracy |
|---|---|---|---|
| Seed-only (baseline) | 1 | 0.1905 | 70.9% |
| Offense-only | 4 | 0.2037 | 68.1% |
| Defense-only | 4 | 0.2156 | 64.4% |
| Offense + defense | 8 | 0.1921 | 69.7% |
| **Seed + offense** | 5 | **0.1880** | **71.4%** |
| Seed + defense | 5 | 0.1911 | 70.5% |
| Seed + offense + defense | 9 | 0.1872 | 70.8% |
| Coin flip | — | 0.2500 | 50% |

- **Offense forecasts better than defense.** Offense had the lower Brier score in 15 of 22 seasons, and the pooled gap (+0.0119) has a season-bootstrap 95% interval of [+0.0026, +0.0217], which excludes zero. The result still holds without the COVID-shortened 2021 season and when any single season is dropped.
- **Shooting matters most.** Effective field-goal percentage is the strongest factor on both sides. Offensive free-throw rate adds almost nothing.
- **Neither side beats seeding on its own,** which is expected because the selection committee already considers efficiency when it seeds teams.
- **Beyond seeding, offense adds real information and defense does not.** Seed + offense is the best overall model. Adding defense on top of seed + offense gives no clear improvement.

See the **Conclusion** and **Limitations** sections of the notebook for the full write-up.

---

## Method

1. **Data:** Kaggle [March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/overview), men's files:
   - `MRegularSeasonDetailedResults.csv`: regular-season box scores (features)
   - `MNCAATourneyDetailedResults.csv`: tournament results (labels)
   - `MNCAATourneySeeds.csv`: seeds (baseline model)
   - `MTeams.csv`: team names
2. **Validation and cleaning:** automated pass/fail checks on every box score, then a logged cleaning step:
   - keep 2003–2025; drop 2020 (no tournament) and 2026 (no results yet)
   - drop First Four games (both teams share a seed)
   - keep 2021 but flag it (COVID-shortened, 62 tournament games)
3. **Feature engineering:**
   - each game is split into two team views, then summed into season totals
   - [Four Factors](https://www.basketball-reference.com/about/factors.html): eFG%, TOV%, ORB%, FT rate, for offense and for defense (allowed)
   - opponent (strength-of-schedule) adjustment and within-season z-scores
   - each matchup is represented as Team A minus Team B
4. **Modeling:** scikit-learn `LogisticRegression` in a scaling pipeline. Offense and defense each get 4 features so the comparison is fair.
5. **Evaluation:**
   - leave-one-season-out testing over 22 seasons
   - Brier score (main metric), log loss and accuracy
   - season-bootstrap confidence intervals, a sign test, coefficient stability checks, factor ablation, and robustness checks (without 2021, drop one season)
6. **GenAI comparison:** ten selected out-of-sample games (favorites, upsets, offense/defense disagreements, a coin flip, a 2021 game) are anonymized as "Team A / Team B" and sent to an LLM with a fixed prompt at temperature 0. Replies are scored objectively (accuracy, Brier) and with a blind 1–5 star rubric.

---

## Running the notebook

Click **Open in Colab** above, then add these keys under **Colab → Secrets** (🔑 icon) and enable notebook access:

| Secret | Needed for |
|---|---|
| `KAGGLE_USERNAME` | downloading the competition data |
| `KAGGLE_KEY` | downloading the competition data |
| `GEMINI_API_KEY` | GenAI comparison section only |

You must also accept the competition rules on Kaggle before the download will work. Then choose **Runtime → Run all**. The cells run top to bottom and later cells depend on variables from earlier ones.

**Optional: open-source LLM.** The GenAI section can also query a local model (e.g. `openai/gpt-oss-20b` in LM Studio). Colab can't reach `localhost`, so either:
- paste a tunnel URL into `LOCAL_BASE_URL`, or
- run the snippet printed by that cell on your own machine and upload the resulting `genai_local_outputs.csv`.

**Dependencies:** `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`, `kagglehub`, `google-genai`. All are preinstalled in Colab or installed by the notebook.

---

## Notebook outline

| Section | Contents |
|---|---|
| Data import | Kaggle download and file overview |
| Data cleaning | Load, visualize coverage, validate, clean with a change log |
| Feature engineering | Four Factors, opponent adjustment, z-scores, matchup differences, feature visuals |
| Modeling | Seed vs. offense vs. defense; Brier by season; coefficients and ablation; robustness |
| Beyond seeding | Seed + offense vs. seed + defense |
| Conclusion and limitations | Auto-generated conclusion, so the numbers always match the results; caveats and future work |
| Bonus: combined models | Does defense add anything once offense is known? Accuracy of all seven models |
| GenAI comparison | Ten anonymized prompts, LLM predictions, blind scoring, head-to-head table |

---

## Current status

- ✅ Data pipeline, feature engineering, modeling, robustness checks and conclusion are complete.
- ✅ The GenAI comparison has run with Gemini (`gemini-3.5-flash-lite`). On the ten games it scored 60% accuracy with a Brier of 0.226, close to the logistic models on the same games. Ten games is a small sample, so the 1,385-game results remain the real benchmark.
- ⏳ **In progress:**
  - open-source model results (LM Studio) are not added yet
  - the 1–5 star reasoning scores are not filled in yet

---

## Limitations (short version)

- The project measures *forecasting* power, not which side "matters more" on the court.
- Each tournament has only about 63 games, so single-season gaps are noisy. The verdict rests on the pooled result.
- The opponent adjustment is a simple one-pass adjustment, not an iterative rating like KenPom.
- The data has no injuries, roster changes or late-season form.
- Covers men's Division I only, 2003–2025.

---

## References

- Kaggle, [March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/overview)
- Basketball-Reference, [Four Factors](https://www.basketball-reference.com/about/factors.html)
- scikit-learn, [`brier_score_loss`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html)
- scikit-learn, [`LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
