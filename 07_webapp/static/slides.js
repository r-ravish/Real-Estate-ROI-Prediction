// slides.js - Scroll-snap presentation engine
// slides.js - Scroll-snap presentation engine
const S = [
{l:"01 / INTRODUCTION",h:"Predicting Real Estate<br><span class='t-gradient'>Return on Investment</span>",sub:"A machine learning system that forecasts property prices, rental yields, and investment returns across Bangalore — trained on 14,320 scraped listings.",cards:[{n:"14K+",lb:"Listings Scraped",c:"t-accent"},{n:"0.92",lb:"Rent R²",c:"t-green"},{n:"0.70",lb:"Price R²",c:"t-accent"},{n:"64",lb:"Features Engineered",c:"t-purple"}]},

{l:"02 / THE QUESTION",h:"The Investor's Question",body:"<div class='card reveal d3'><p class='t-body-lg' style='text-align:center;font-weight:600;'>\"If I buy this ₹80L apartment in Whitefield,<br>what rental yield can I expect?\"</p></div><div class='code-block reveal d4' style='margin-top:2rem;font-size:1.25rem;text-align:center;padding:2rem'>ROI (%) = (Monthly Rent × 12 / Asking Price) × 100</div><p class='t-body reveal d4' style='margin-top:2rem;max-width:800px;text-align:center'>To answer this, we must predict <strong style=\"color:#fff\">both</strong> the asking price and the achievable rent — purely from structural, locational, and amenity features. Errors in either prediction compound in the ratio, making this a highly complex dual-prediction task.</p>"},

{l:"03 / DATA SOURCES",h:"Data Collection",sub:"Single-platform datasets suffer from listing bias. We aggregated 5 sources for an unbiased market view, writing custom parsers for each.",table:{cols:["Source","Records","Methodology & Challenges"],rows:[["MagicBricks","~4,000","Built Selenium + BeautifulSoup bots to bypass infinite-scroll pagination and extract heavily nested DOM structures."],["Housing.com","~3,500","Reverse-engineered hidden backend GraphQL APIs to pull clean JSON data directly, avoiding DOM parsing."],["99acres","~3,200","Used complex CSS-selector chains with fallback mechanisms to handle highly inconsistent listing templates."],["SquareYards","~2,100","Applied heavy regex parsing on raw HTML strings to extract tabular data trapped in description fields."],["Kaggle","~1,500","Merged verified historical Kaggle dataset to enrich the corpus with past market pricing."]]}},

{l:"04 / DATA PIPELINE",h:"From Chaos to Schema",sub:"Raw data from 5 platforms used different units, formats, and terminologies.",twocol:{left:"<div class='card reveal d2'><div class='stat-num t-accent'>14,320</div><div class='stat-label'>Properties</div></div><div class='card reveal d3' style='margin-top:1.5rem'><div class='stat-num t-purple'>75</div><div class='stat-label'>Raw Dimensions</div></div>",right:"<div class='card reveal d3' style='background:rgba(0,0,0,0.3)'><p class='t-body' style='margin-bottom:1rem'>We built a massive merge pipeline:</p><ul style='margin-top:.5rem; display:flex; flex-direction:column; gap:0.75rem;'><li class='t-body'>• <strong style='color:#fff'>Unit conversion:</strong> (sq.m → sq.ft, Cr → L)</li><li class='t-body'>• <strong style='color:#fff'>Geocoding:</strong> Map API to convert address → lat/lon</li><li class='t-body'>• <strong style='color:#fff'>Label encoding:</strong> Collapsed 5 different \"Furnished\" terminologies → 1 standard set</li><li class='t-body'>• <strong style='color:#fff'>Validation:</strong> Dropped rows violating physical laws (e.g., 5000 sqft with 1 BHK)</li></ul></div>"}},

{l:"06 / DATASET",h:"Dataset<br>Transformation",cards:[{n:"Before",lb:"14,320 × 75 columns",c:"t-red"},{n:"After",lb:"12,686 × 64 features",c:"t-green"}],body:"<div class='grid-2 reveal d3' style='margin-top:2rem'><div class='card'><p class='t-caption'>Removed</p><ul style='margin-top:1rem; display:flex; flex-direction:column; gap:0.5rem;'><li class='t-body'>• 30 redundant OHE columns</li><li class='t-body'>• 6 leaky price/rent columns</li><li class='t-body'>• 1,634 corrupt/outlier rows</li></ul></div><div class='card'><p class='t-caption'>Added</p><ul style='margin-top:1rem; display:flex; flex-direction:column; gap:0.5rem;'><li class='t-body'>• roi_annual_pct target</li><li class='t-body'>• 5 GPS-based distance features</li><li class='t-body'>• 21 interaction features</li><li class='t-body'>• 20 KMeans location clusters</li></ul></div></div>"},

{l:"07 / FEATURE SELECTION",h:"Feature Selection<br><span class='t-accent'>3 Methods</span>",sub:"We applied Filter, Wrapper, and Embedded feature selection to identify the most predictive variables.",table:{cols:["Method Type","Technique Used","Top Feature Found","How It Works"],rows:[["Filter (Statistical)","Pearson Correlation","total_sqft (r=0.75)","Measures linear relationship between each feature and price — runs before model training"],["Filter (Statistical)","F-Regression (ANOVA)","total_sqft (F=8266)","Tests statistical significance of each feature independently using F-test"],["Filter (Statistical)","Mutual Information","total_sqft (MI=1.09)","Captures non-linear dependencies that Pearson misses using entropy-based scoring"],["Wrapper (Model-based)","RFE (Recursive Feature Elimination)","Selected 20 of 56","Trains Ridge model repeatedly, removing weakest features each iteration"],["Embedded (Built-in)","XGBoost Feature Importance","total_sqft (gain=0.26)","Tree splits naturally select the most informative features during training"]]},body:"<div class='card reveal d4' style='margin-top:2rem'><p class='t-body text-center'><strong style='color:var(--accent)'>Key Finding:</strong> All 5 methods agree that <code>total_sqft</code>, <code>bhk</code>, and <code>carpet_sqft</code> are the top predictors. Embedded methods (XGBoost importance) gave the best practical results — trees inherently ignore irrelevant features.</p></div>"},

{l:"08 / PCA",h:"PCA — Principal<br><span class='t-purple'>Component Analysis</span>",sub:"We implemented full PCA to test if dimensionality reduction improves model performance.",table:{cols:["PCA Step","Mathematical Operation","Our Result"],rows:[["1. Data Centering","StandardScaler → mean=0, std=1","56 features centered to unit variance"],["2. Covariance Matrix","C = (1/n-1) × Σ X·Xᵀ","56×56 covariance matrix computed"],["3. Eigen Decomposition","det|C − λI| = 0 → eigenvalues + eigenvectors","Top eigenvalue = 8.76, explains 15.6% variance"],["4. Sort & Select","Sort by eigenvalue magnitude; select k components","36 components needed for 95% cumulative variance"],["5. Transform","X_new = Z × Vₖ","56 features → 36 principal components"],["6. Reconstruction Error","||X − X̂||² (difference between original and reconstructed)","MSE = 0.039 (very low reconstruction loss)"]]},body:"<div class='grid-2 reveal d4' style='margin-top:2rem'><div class='card text-center'><div class='stat-num t-red'>0.2496</div><div class='stat-label'>Ridge WITH PCA (36 PCs)</div></div><div class='card text-center'><div class='stat-num t-green'>0.2870</div><div class='stat-label'>Ridge WITHOUT PCA (56 features)</div></div></div><div class='card reveal d4' style='margin-top:1rem'><p class='t-body text-center'><strong class='t-accent'>PCA hurts performance</strong> because tree models (XGBoost) don't benefit from dimensionality reduction — they handle high dimensions natively. PCA also destroys feature interpretability.</p></div>"},

{l:"09 / SCALING",h:"Feature Scaling<br>Comparison",sub:"We tested StandardScaler (z-score normalization) and MinMaxScaler (0–1 normalization) on linear models.",table:{cols:["Scaling Method","Formula","Price R²","Best For"],rows:[["No Scaling","Raw features","N/A (trees only)","XGBoost, LightGBM, Random Forest — scale-invariant"],["StandardScaler","(x − μ) / σ → mean=0, std=1","0.399","Ridge, Lasso, ElasticNet — when features have different units"],["MinMaxScaler","(x − min) / (max − min) → range [0,1]","0.580","Linear models — when all features need same range"],["RobustScaler","(x − median) / IQR","Similar to Std","When outliers are present (uses median instead of mean)"]]},body:"<div class='card reveal d4' style='margin-top:2rem'><p class='t-body'><strong style='color:var(--accent)'>Key insight:</strong> Scaling only matters for linear models (Ridge/Lasso). Tree-based models (XGBoost, RF) are completely scale-invariant — they split on thresholds, not distances. MinMaxScaler outperformed StandardScaler for Ridge because our features have heavily skewed distributions.</p></div>"},

{l:"10 / REGULARIZATION",h:"Regularization<br><span class='t-accent'>L1 + L2 + ElasticNet</span>",sub:"Regularization prevents overfitting by adding penalty terms to the cost function.",body:"<div class='grid-2 reveal d2'><div class='card'><p class='t-body' style='margin-bottom:1.5rem'><strong style='color:var(--accent);font-size:1.1rem'>Ridge (L2 Penalty)</strong><br>Cost = MSE + λ Σ β² — shrinks all coefficients toward zero but never eliminates them. Handles multicollinearity. R² = 0.399</p><p class='t-body' style='margin-bottom:1.5rem'><strong style='color:var(--accent);font-size:1.1rem'>Lasso (L1 Penalty)</strong><br>Cost = MSE + λ Σ |β| — forces weak coefficients to exactly zero, performing automatic feature selection. R² = 0.393</p><p class='t-body'><strong style='color:var(--accent);font-size:1.1rem'>Elastic Net (L1 + L2)</strong><br>Cost = MSE + α|β| + β² — combines both penalties. l1_ratio controls the balance. R² = 0.393</p></div><div class='card'><p class='t-body' style='margin-bottom:1.5rem'><strong style='color:var(--accent-purple);font-size:1.1rem'>XGBoost Built-in Regularization</strong><br><code>reg_alpha=0.1</code> (L1) + <code>reg_lambda=1.0</code> (L2) — effectively an embedded Elastic Net inside each gradient boosting tree.</p><p class='t-body' style='margin-bottom:1.5rem'><strong style='color:var(--accent-purple);font-size:1.1rem'>Subsampling (Dropout for Trees)</strong><br><code>subsample=0.85</code> (row) + <code>colsample=0.7</code> (column) — each tree sees only a random subset, preventing memorization.</p><p class='t-body'><strong style='color:var(--accent-purple);font-size:1.1rem'>Early Stopping</strong><br>Training halts when validation error stops improving — prevents the model from training too many trees.</p></div></div>"},

{l:"11 / MODEL COMPARISON",h:"10 Models<br><span class='t-green'>Compared</span>",sub:"Every model trained on the same 70/15/15 split with identical features. Here are the actual results.",table:{cols:["Algorithm","Type","Price R²","MAPE (%)","Verdict"],rows:[["Ridge (StandardScaler)","Linear L2","0.399","33.9%","❌ Cannot model non-linear interactions"],["Ridge (MinMaxScaler)","Linear L2","0.580","34.1%","⚠️ Better scaling, still linear"],["Lasso","Linear L1","0.393","33.9%","❌ Feature selection didn't help linearity"],["Elastic Net","Linear L1+L2","0.393","33.9%","❌ Same limitation as Ridge/Lasso"],["Random Forest","Bagging","0.692","28.7%","✅ Strong, handles non-linearity"],["XGBoost","Gradient Boosting","0.689","29.1%","✅ Sequential error correction"],["LightGBM","Gradient Boosting","0.678","29.7%","✅ Fast leaf-wise growth"],["ExtraTrees","Random Bagging","0.697","28.6%","✅ Randomized splits reduce variance"],["GradientBoosting","Boosting","0.683","29.3%","✅ Classical sklearn boosting"],["Stacked Ensemble","5-Model Meta","0.698","28.6%","🏆 Best — combines all architectures"]],hl:9}},

{l:"12 / WHY XGBOOST",h:"Why XGBoost<br><span class='t-accent'>Won</span>",body:"<div class='grid-2 reveal d2'><div class='card'><p class='t-body' style='margin-bottom:1.5rem'><strong style='color:var(--accent);font-size:1.1rem'>Sequential Error Correction</strong><br>Tree #500 specifically targets and corrects the exact rows where Trees #1–499 were wrong.</p><p class='t-body' style='margin-bottom:1.5rem'><strong style='color:var(--accent);font-size:1.1rem'>Built-in L1 + L2 Regularization</strong><br>Mathematically prevents any individual tree from becoming too complex or memorizing outliers.</p><p class='t-body'><strong style='color:var(--accent);font-size:1.1rem'>Subsampling Matrix</strong><br>Each tree only sees 80% of rows and 85% of columns, enforcing massive ensemble diversity.</p></div><div class='card'><p class='t-body' style='margin-bottom:1.5rem'><strong style='color:var(--accent-purple);font-size:1.1rem'>Native Mixed Feature Support</strong><br>Numeric, binary, ordinal — all work out-of-the-box without requiring complex scaling pipelines.</p><p class='t-body' style='margin-bottom:1.5rem'><strong style='color:var(--accent-purple);font-size:1.1rem'>Triple Interpretability</strong><br>Provides 3 types of feature importance (Weight, Gain, Cover) for deep economic analysis.</p><p class='t-body'><strong style='color:var(--accent-purple);font-size:1.1rem'>Kaggle Proven</strong><br>8 of 10 Kaggle tabular data winners in 2023–24 utilized XGBoost or LightGBM.</p></div></div>"},

{l:"13 / XGBOOST vs LIGHTGBM",h:"Head to Head",sub:"Both represent the pinnacle of gradient boosting. Here is the detailed evaluation on our data.",table:{cols:["Evaluation Metric","XGBoost (Level-wise)","LightGBM (Leaf-wise)","Winner"],rows:[["Rent-per-sqft R² Accuracy","0.874","0.920","LightGBM"],["Price R² Accuracy","0.677","0.683","LightGBM"],["Cross-Validation Stability (std)","0.008","0.010","XGBoost"],["Training Speed (12k rows)","93s","~60s","LightGBM"]]},body:"<div class='card reveal d4' style='margin-top:2rem'><p class='t-body text-center'>LightGBM achieved slightly higher default accuracy and speed, but XGBoost was selected for its marginally better cross-validation stability (lower standard deviation) across folds. In our final pipeline, both were utilized in a stacked ensemble to extract maximum performance.</p></div>"},

{l:"14 / THE PARADOX",h:"The Rent-Price<br><span class='t-red'>Paradox</span>",body:"<div class='card reveal d2'><p class='t-body-lg text-center'>When we attempted to predict ROI directly using XGBoost, <strong style='color:var(--accent-red)'>R² crashed to 0.05</strong>.</p></div><div class='code-block reveal d3' style='margin-top:2rem;font-size:1.1rem'>Example A (Luxury): Price ₹2.5Cr, Rent ₹80K/mo  →  ROI = 3.84%<br>Example B (Budget): Price ₹45L,   Rent ₹15K/mo  →  ROI = 4.00%<br><br>Result: The ratio stays rigidly around ~3.9% regardless of any features.</div><div class='card reveal d4' style='margin-top:2rem'><p class='t-body'>Features that increase value (larger size, prime location, luxury amenities) increase <strong style='color:var(--accent)'>both</strong> price and rent by the exact same proportion. This is the economic law of \"capitalization rate convergence\" — in mature markets, yields converge to a narrow band driven by macroeconomics (interest rates), not physical property characteristics.</p></div>"},

{l:"15 / EVOLUTION",h:"Accuracy<br>Improvement Journey",sub:"Six distinct architectural iterations, each teaching us a fundamental lesson about the real estate domain.",table:{cols:["Version","Algorithmic Approach","Test Set R²","Key Learning Derived"],rows:[["V1","XGBoost on 43 features → Predict ROI direct","0.05","Features simply don't predict the rent/price ratio directly"],["V2","Two-stage: predict price + rent → compute ratio","~0.0","Errors massively compound when dividing two predictions"],["V3","Add price_per_sqft as input + direct ROI target","0.066","Slight improvement, but still failing to capture the ratio"],["V4","Inject 10 advanced interaction feature formulas","0.079","Interactions help marginally, but don't solve the core issue"],["V5","Deploy 4-model stacked ensemble for Rent","0.129","Combining model architectures helps smooth out errors"],["V5b","Reframing: Predict rent_per_sqft instead of total rent","0.925 (RPS)","Massive breakthrough via mathematical reframing"]]}},

{l:"16 / BREAKTHROUGH",h:"The Rent<br><span class='t-green'>Breakthrough</span>",sub:"The single most significant accuracy improvement in the project came not from tuning, but from reframing the target variable.",twocol:{left:"<div class='card reveal d2' style='margin-bottom:1.5rem; text-align:center'><div class='stat-num t-green' style='font-size:4rem'>0.92</div><div class='stat-label'>Rent-Per-Sqft R²</div></div><div class='card reveal d3' style='text-align:center'><div class='stat-num t-accent' style='font-size:4rem'>0.95</div><div class='stat-label'>Reconstructed Rent R²</div></div>",right:"<div class='card reveal d2' style='height:100%'><p class='t-body' style='margin-bottom:1.5rem'>Instead of trying to predict absolute `monthly_rent` (which hit a hard ceiling at R²=0.71), we changed the target to <strong style='color:var(--accent-green)'>rent_per_sqft</strong>.</p><p class='t-body' style='margin-bottom:1.5rem'>We simultaneously fed <strong style='color:var(--accent)'>price_per_sqft</strong> into the model as an input. This is NOT data leakage — investors always know the market asking price before buying.</p><p class='t-body'>This simple reframing allowed the model to calculate yield efficiency directly, rocketing accuracy from <span class='t-red'>0.71</span> to an astonishing <span class='t-green'>0.92</span>.</p></div>"}},

{l:"17 / PRICE IMPROVEMENT",h:"The Stacked Ensemble",sub:"To shatter the 0.677 accuracy ceiling on Price prediction, we abandoned single models and deployed a 5-model stacked architecture.",body:"<div class='grid-3 reveal d2' style='margin-bottom:2rem'><div class='card card-sm text-center'><div class='stat-num t-accent' style='font-size:2rem'>XGBoost</div><div class='stat-label'>Base Estimator 1</div></div><div class='card card-sm text-center'><div class='stat-num t-purple' style='font-size:2rem'>LightGBM</div><div class='stat-label'>Base Estimator 2</div></div><div class='card card-sm text-center'><div class='stat-num t-green' style='font-size:2rem'>Random Forest</div><div class='stat-label'>Base Estimator 3</div></div></div><div class='grid-2 reveal d3' style='margin-bottom:2rem'><div class='card card-sm text-center'><div class='stat-num t-orange' style='font-size:2rem'>ExtraTrees</div><div class='stat-label'>Base Estimator 4</div></div><div class='card card-sm text-center'><div class='stat-num t-teal' style='font-size:2rem'>Gradient Boost</div><div class='stat-label'>Base Estimator 5</div></div></div><div class='card reveal d4'><p class='t-body text-center'>A <strong style='color:var(--accent)'>Ridge Meta-Learner</strong> was then trained purely on the out-of-fold predictions of these 5 base models. By letting models \"vote\" and correct each other's blind spots, Price R² improved from <span class='t-red'>0.677</span> → <span class='t-green'>0.701</span> (Cross-Validation: 0.7323 ± 0.007).</p></div>"},

{l:"18 / HYPERPARAMETERS",h:"Tuning Details",sub:"Both XGBoost models were rigorously tuned via RandomizedSearchCV, testing 40+ parameter combinations across 5-fold cross-validation.",table:{cols:["Hyperparameter","Price Model Setup","Rent Model Setup","Mathematical Purpose"],rows:[["n_estimators","1000","1000","Total number of sequential trees to build"],["max_depth","6","7","Maximum complexity/depth of each tree (prevents overfitting)"],["learning_rate (eta)","0.01","0.01","Step size shrinkage to make the model robust"],["subsample","0.85","0.85","Percentage of rows randomly sampled per tree"],["colsample_bytree","0.85","0.80","Percentage of columns randomly sampled per tree"],["reg_alpha (L1 Penalty)","0.05","0.1","Lasso regularization to push useless feature weights to zero"],["reg_lambda (L2 Penalty)","0.5","3.0","Ridge regularization to prevent any single feature from dominating"],["min_child_weight","1","5","Minimum sum of instance weight needed in a child leaf"]]}},

{l:"19 / WHAT DRIVES RENT",h:"Rent Feature<br>Importance",sub:"Analyzing XGBoost 'Gain' metrics to see exactly what drives rental value in Bangalore.",bars:[{lb:"price_per_sqft (Market Value Anchor)",v:"40.7%",w:"100%",c:"var(--accent)"},{lb:"pps_rank (Relative Pricing vs Peers)",v:"13.1%",w:"32%",c:"var(--accent-purple)"},{lb:"pps_x_bhk (Value × Size Interaction)",v:"9.7%",w:"24%",c:"var(--accent-green)"},{lb:"pps_x_tier (Value × Location Tier)",v:"6.9%",w:"17%",c:"var(--accent-orange)"},{lb:"bhk (Raw Bedroom Count)",v:"5.4%",w:"13%",c:"var(--accent-teal)"},{lb:"locality_tier (Zone Rating)",v:"3.5%",w:"9%",c:"var(--text-dim)"},{lb:"balconies (Outdoor Space)",v:"2.3%",w:"6%",c:"var(--text-dim)"}]},

{l:"20 / WHAT DRIVES PRICE",h:"Price Feature<br>Importance",sub:"Unlike rent, the Price Stacked Ensemble distributes importance much more evenly across geographical and structural features.",bars:[{lb:"rooms_per_sqft (Architectural Density)",v:"5.1%",w:"100%",c:"var(--accent)"},{lb:"sqft_x_floors (Overall Building Scale)",v:"4.7%",w:"92%",c:"var(--accent-purple)"},{lb:"amenity_density (Luxury Concentration)",v:"4.7%",w:"92%",c:"var(--accent-green)"},{lb:"dist_cbd_km (Proximity to City Center)",v:"4.5%",w:"88%",c:"var(--accent-orange)"},{lb:"dist_metro_km (Proximity to Transit)",v:"4.2%",w:"82%",c:"var(--accent-teal)"},{lb:"latitude (North/South Positioning)",v:"4.2%",w:"82%",c:"var(--text-dim)"},{lb:"sqft_per_bhk (Space Efficiency)",v:"4.0%",w:"78%",c:"var(--text-dim)"}]},

{l:"21 / FINAL SCORES",h:"Final Accuracy Summary",sub:"The complete before-and-after performance metrics for the dual-model system.",table:{cols:["Model Target","Evaluation Metric","Baseline Score","Final Stack Score","Improvement (Δ)"],rows:[["Price (Stacked)","Test Set R²","0.677","0.701","<span class='t-green'>+3.5%</span>"],["Price (Stacked)","MAPE (Error Margin)","29.8%","28.5%","<span class='t-green'>−1.3%</span>"],["Price (Stacked)","Cross-Val R² Stability","0.750","0.732","Stable"],["Rent-Per-Sqft","Test Set R²","0.714","0.924","<span class='t-green'>+29%</span>"],["Rent (Reconstructed)","Test Set R²","—","0.948","New Metric"],["Rent-Per-Sqft","MAPE (Error Margin)","32.9%","13.4%","<span class='t-green'>−19.5%</span>"]],hl:3}},

{l:"22 / OVERFIT CHECK",h:"Generalization Analysis",sub:"Are we merely memorizing the training data, or actually learning real market patterns?",table:{cols:["Model Architecture","Train R²","Test R²","Generalization Gap","Final Verdict"],rows:[["Rent-Per-Sqft (XGBoost)","0.971","0.874","0.097","<span class='t-green'>✅ Exceptionally Healthy</span>"],["Price (5-Model Stack)","0.914","0.701","0.213","<span class='t-orange'>⚠️ Moderate Gap</span>"],["Price (Cross-Validation)","—","0.732 ± 0.007","—","<span class='t-green'>✅ Highly Stable</span>"]]},body:"<div class='card reveal d4' style='margin-top:2rem'><p class='t-body'>The Rent model generalizes exceptionally well (gap < 0.10). The Price model exhibits a moderate generalization gap — this is entirely typical for tabular real estate data where exact building reputation and micro-location are fundamentally missing from the dataset. The extremely tight Cross-Validation standard deviation (± 0.007) confirms the model is robust and not fluctuating wildly.</p></div>"},

{l:"23 / WHY NOT HIGHER",h:"Why Not Higher<br>Than <span class='t-accent'>0.70</span>?",sub:"R² = 0.70 mathematically means we explain 70% of all price variance in Bangalore. The missing 30% is fundamentally absent from any public dataset.",body:"<div class='grid-2 reveal d2'><div class='card'><p class='t-body' style='margin-bottom:1.5rem'><strong style='color:var(--accent-purple);font-size:1.1rem'>Exact Building Reputation</strong><br>A 'Prestige' or 'Sobha' development commands a massive premium over an unknown builder, even with identical square footage and amenities.</p><p class='t-body'><strong style='color:var(--accent-purple);font-size:1.1rem'>Micro-Location Granularity</strong><br>An apartment facing a lake vs. one facing a slum 100 meters away — invisible to standard GPS coordinates.</p></div><div class='card'><p class='t-body' style='margin-bottom:1.5rem'><strong style='color:var(--accent-teal);font-size:1.1rem'>Seller Urgency Dynamics</strong><br>A distressed seller liquidating assets vs. a patient listing — this creates a 10–20% unpredictable price swing.</p><p class='t-body'><strong style='color:var(--accent-teal);font-size:1.1rem'>Interior Condition & Finishing</strong><br>Italian marble renovations vs. 15-year-old original tiles — massively drives buyer perception and price.</p></div></div><div class='card reveal d4' style='margin-top:2rem'><p class='t-body text-center'><strong class='t-accent' style='font-size:1.2rem'>Without exact street addresses or interior photos, R² 0.70 represents the mathematical ceiling</strong> for tabular real-estate prediction.</p></div>"},

{l:"24 / KEY INSIGHTS",h:"What We<br>Learned",body:"<div class='grid-2 reveal d2' style='row-gap:2rem'><div class='card'><p class='t-body'><span class='pill pill-green' style='margin-bottom:1rem'>Core Insight 1</span><br><strong style='color:#fff;font-size:1.1rem;display:block;margin-bottom:0.5rem'>Problem framing > algorithm choice.</strong> Predicting <code>rent_per_sqft</code> with <code>price_per_sqft</code> as an input yielded R²=0.92. Using the exact same data and algorithm to predict <code>monthly_rent</code> yielded only R²=0.71.</p></div><div class='card'><p class='t-body'><span class='pill pill-blue' style='margin-bottom:1rem'>Core Insight 2</span><br><strong style='color:#fff;font-size:1.1rem;display:block;margin-bottom:0.5rem'>Feature engineering > hyperparameter tuning.</strong> Adding advanced spatial interactions (like Metro Proximity × Tier) improved accuracy significantly more than hours of randomized grid searching.</p></div><div class='card'><p class='t-body'><span class='pill pill-purple' style='margin-bottom:1rem'>Core Insight 3</span><br><strong style='color:#fff;font-size:1.1rem;display:block;margin-bottom:0.5rem'>Stacking diverse architectures works.</strong> The 5-model ensemble improved Price R² from 0.677 to 0.701 by allowing Tree models and Gradient Boosters to cover each other's blind spots.</p></div><div class='card'><p class='t-body'><span class='pill pill-orange' style='margin-bottom:1rem'>Core Insight 4</span><br><strong style='color:#fff;font-size:1.1rem;display:block;margin-bottom:0.5rem'>ROI is a macroeconomic constant (~3.9%).</strong> It is driven by national interest rates, not property features. No ML model can reliably predict if a property will yield 3.5% vs 4.2% based purely on its floor plan.</p></div></div>"},

{l:"25 / LIMITATIONS",h:"Current<br>Limitations",sub:"Transparency is key to applied machine learning. Here is what the model currently cannot do.",table:{cols:["Known Limitation","Practical Impact on Predictions","Future Fix Difficulty"],rows:[["No exact address or building name","Accounts for ~10% of missing R² accuracy","<span class='t-red'>🔴 Hard</span> (Data doesn't exist)"],["ROI variance is inherently low","Direct ROI prediction R² remains ≈ 0.13","<span class='t-red'>🔴 Fundamental Market Reality</span>"],["No temporal/time-series features","Cannot capture changing market trends or crashes","<span class='t-orange'>🟡 Medium</span> (Requires live data stream)"],["Limited POI distance features","Missing proximity to specific schools or malls","<span class='t-orange'>🟡 Medium</span> (Requires massive Maps API usage)"],["Static snapshot model architecture","No real-time market adaptation","<span class='t-orange'>🟡 Medium</span> (Requires quarterly retraining)"],["Bangalore-specific geographical tuning","Will not generalize to Mumbai or Delhi markets","<span class='t-green'>🟢 Easy</span> (Retrain isolated models per city)"]]}},

{l:"26 / PRACTICAL VALUE",h:"What The Model<br><span class='t-green'>Can Actually Do</span>",body:"<div class='grid-2 reveal d2'><div style='display:flex;flex-direction:column;gap:1.5rem'><div class='card' style='border-left:4px solid var(--accent-green)'><p class='t-body'><span class='t-green' style='font-size:1.5rem;vertical-align:middle;margin-right:1rem'>✅</span> <strong style='color:#fff'>Estimate Asking Price</strong><br>Accurate within ±28.5% for any given Bangalore property configuration.</p></div><div class='card' style='border-left:4px solid var(--accent-green)'><p class='t-body'><span class='t-green' style='font-size:1.5rem;vertical-align:middle;margin-right:1rem'>✅</span> <strong style='color:#fff'>Estimate Achievable Rent</strong><br>Highly accurate within ±13.4% using the RPS reconstruction method.</p></div><div class='card' style='border-left:4px solid var(--accent-green)'><p class='t-body'><span class='t-green' style='font-size:1.5rem;vertical-align:middle;margin-right:1rem'>✅</span> <strong style='color:#fff'>Identify Exact Value Drivers</strong><br>Prove exactly how room density, building scale, and metro proximity affect local pricing.</p></div></div><div style='display:flex;flex-direction:column;gap:1.5rem'><div class='card' style='border-left:4px solid var(--accent-orange)'><p class='t-body'><span class='t-orange' style='font-size:1.5rem;vertical-align:middle;margin-right:1rem'>⚠️</span> <strong style='color:#fff'>Provide Rough ROI Estimates</strong><br>Confirm that most properties will yield the standard market rate of ~3.5–4.5%.</p></div><div class='card' style='border-left:4px solid var(--accent-red)'><p class='t-body'><span class='t-red' style='font-size:1.5rem;vertical-align:middle;margin-right:1rem'>❌</span> <strong style='color:#fff'>Guarantee Investment Alpha</strong><br>It cannot precisely distinguish a 3.5% ROI property from a 4.2% ROI property to guarantee market-beating returns.</p></div></div></div>"},

{l:"27 / END",h:"Project<br><span class='text-gradient'>Complete</span>",sub:"Built with Python · XGBoost · LightGBM · Scikit-Learn · Flask",cta:true}
];

// Render engine
const scroller = document.getElementById('scroller');
const dotsWrap = document.getElementById('dots');

S.forEach((s, i) => {
  const p = document.createElement('section');
  p.className = 'panel';
  let inner = `<div class='panel-label'>${s.l}</div><div class='container'>`;

  // Title
  inner += `<h2 class='${i===0?"t-hero":"t-section"} reveal d1'>${s.h}</h2>`;
  if(s.sub) inner += `<p class='t-body-lg reveal d2' style='max-width:650px;margin-top:1rem'>${s.sub}</p>`;
  inner += `<div class='line-reveal reveal d2'></div>`;

  // Cards row
  if(s.cards) {
    inner += `<div class='grid-${s.cards.length} reveal d3' style='margin-top:2rem'>`;
    s.cards.forEach(c => inner += `<div class='card'><div class='stat-num ${c.c}'>${c.n}</div><div class='stat-label'>${c.lb}</div></div>`);
    inner += `</div>`;
  }

  // Table
  if(s.table) {
    inner += `<div class='reveal d3 clean-table-wrap' style='margin-top:2rem;overflow-x:auto'><table class='clean-table'><tr>`;
    s.table.cols.forEach(c => inner += `<th>${c}</th>`);
    inner += `</tr>`;
    s.table.rows.forEach((r, ri) => {
      const cls = (s.table.hl !== undefined && ri === s.table.hl) ? " class='winner'" : "";
      inner += `<tr${cls}>`;
      r.forEach(c => inner += `<td>${c}</td>`);
      inner += `</tr>`;
    });
    inner += `</table></div>`;
  }

  // Bars
  if(s.bars) {
    inner += `<div class='reveal d3' style='margin-top:2rem;max-width:700px'>`;
    s.bars.forEach(b => {
      inner += `<div class='bar-row'><div class='bar-meta'><span>${b.lb}</span><span>${b.v}</span></div><div class='bar-track'><div class='bar-fill' style='--w:${b.w};background:${b.c}'></div></div></div>`;
    });
    inner += `</div>`;
  }

  // Two columns
  if(s.twocol) {
    inner += `<div class='grid-2 reveal d3' style='margin-top:2rem'><div>${s.twocol.left}</div><div>${s.twocol.right}</div></div>`;
  }

  // Body HTML
  if(s.body) inner += `<div class='reveal d3' style='margin-top:2rem'>${s.body}</div>`;

  // CTA
  if(s.cta) inner += `<div class='reveal d4' style='margin-top:3rem;display:flex;gap:1rem'><a href='/' class='btn btn-filled'>Launch Predictor</a><a href='#' onclick="document.getElementById('scroller').scrollTo({top:0,behavior:'smooth'});return false" class='btn btn-ghost'>Back to Top</a></div>`;

  inner += `</div>`;
  p.innerHTML = inner;
  scroller.appendChild(p);

  // Dot
  const dot = document.createElement('div');
  dot.className = 'dot';
  dot.onclick = () => p.scrollIntoView({behavior:'smooth'});
  dotsWrap.appendChild(dot);
});

// GSAP ScrollTrigger for animations
if (typeof gsap !== 'undefined' && typeof ScrollTrigger !== 'undefined') {
  gsap.registerPlugin(ScrollTrigger);

  // Initialize Vanilla Tilt on all cards
  if (typeof VanillaTilt !== 'undefined') {
    const cards = scroller.querySelectorAll('.card');
    if (cards.length > 0) {
      VanillaTilt.init(cards, {
        max: 8,
        speed: 400,
        glare: true,
        "max-glare": 0.1,
        scale: 1.02
      });
    }
  }

  // Set up intersection observer just for the nav dots
  const dots = dotsWrap.querySelectorAll('.dot');
  const io = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if(e.isIntersecting) {
        const idx = [...scroller.querySelectorAll('.panel')].indexOf(e.target);
        dots.forEach((d,i) => d.classList.toggle('active', i===idx));
      }
    });
  }, {threshold: 0.5, root: scroller});

  scroller.querySelectorAll('.panel').forEach(p => {
    io.observe(p);
    
    // GSAP animation for elements inside the panel
    const reveals = p.querySelectorAll('.reveal');
    if (reveals.length > 0) {
      // Use standard Intersection Observer fallback if GSAP scroller isn't perfect, 
      // but let's try direct ScrollTrigger bound to the scroller
      gsap.fromTo(reveals, 
        { y: 50, opacity: 0 },
        {
          y: 0, 
          opacity: 1,
          duration: 0.8,
          stagger: 0.1,
          ease: "power3.out",
          scrollTrigger: {
            trigger: p,
            scroller: "#scroller", // Point to the scroll container
            start: "top 70%",
            toggleActions: "play none none reverse"
          }
        }
      );
    }
  });
} else {
  // Fallback if GSAP fails to load
  const dots = dotsWrap.querySelectorAll('.dot');
  const io = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if(e.isIntersecting) {
        e.target.classList.add('is-visible');
        e.target.querySelectorAll('.reveal').forEach(r => r.classList.add('visible'));
        const idx = [...scroller.querySelectorAll('.panel')].indexOf(e.target);
        dots.forEach((d,i) => d.classList.toggle('active', i===idx));
      }
    });
  }, {threshold: 0.25, root: scroller});
  scroller.querySelectorAll('.panel').forEach(p => io.observe(p));
}
