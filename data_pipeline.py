"""
Real Transformer Data Pipeline
================================
Datasets: CurrentVoltage, Overview, Power, PowerFactor, TotalPower
Period  : June 2019 – April 2020  (~10 months of IoT readings)

Steps:
  A. Merge all 5 CSVs on timestamp
  B. Clean / impute
  C. Feature engineering (domain-knowledge)
  D. Anomaly / fault labelling (rule-based, IEC/IEEE thresholds)
  E. EDA plots (11 figures)
  F. Model training & evaluation on real data
  G. Inference demo
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings, joblib
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                              f1_score, accuracy_score, roc_auc_score,
                              roc_curve)
from sklearn.preprocessing import label_binarize
from xgboost import XGBClassifier

root=os.getcwd()

SRC = 'data' # folder to store all the datasets
OUT = 'outputs' # folder to store all the plots
MDL = 'models' # folder to store all the models

os.makedirs(root+"/"+OUT)
os.makedirs(root+"/"+MDL)

FAULT_NAMES  = ['Normal', 'Thermal', 'Electrical', 'Mechanical'] # Fault types
FAULT_COLORS = ['#2ecc71', '#e74c3c', '#f39c12', '#9b59b6'] # Color coding the faults

# ════════════════════════════════════════════════════════════
# A. LOAD & MERGE
# ════════════════════════════════════════════════════════════
print("="*62)
print("REAL DATA PIPELINE — TRANSFORMER IoT DATASETS")
print("="*62)

# funciton for loading all the datasets present in the 'SRC' path
def load(name):
    path=os.getcwd()
    df = pd.read_csv(path+f'/{SRC}/{name}.csv', parse_dates=['DeviceTimeStamp'])
    df['ts'] = df['DeviceTimeStamp'].dt.floor('min')
    return df.drop(columns=['DeviceTimeStamp'])


def run_pipeline():

    #loading the datasets present in the 'data' folder
    cv = load('CurrentVoltage')
    ov = load('Overview')
    pw = load('Power')
    pf = load('PowerFactor')
    tp = load('TotalPower')


    # merging all the datasets on the 'ts' column
    m = (cv
        .merge(ov, on='ts', how='outer')
        .merge(pw, on='ts', how='outer')
        .merge(pf, on='ts', how='outer')
        .merge(tp, on='ts', how='outer')
        .sort_values('ts')
        .reset_index(drop=True))

    # renaming the 'ts' column to 'DeviceTimeStamp'
    m = m.rename(columns={'ts': 'DeviceTimeStamp'})
    print(f"\nA. Merged: {m.shape[0]:,} rows × {m.shape[1]} columns")
    print(f"   Period : {m['DeviceTimeStamp'].min()} → {m['DeviceTimeStamp'].max()}")

    # ════════════════════════════════════════════════════════════
    # B. CLEAN
    # ════════════════════════════════════════════════════════════
    print("\nB. Cleaning …")

    # Forward-fill then back-fill (sensor dropout recovery)
    num_cols = m.select_dtypes(include='number').columns.tolist()
    m[num_cols] = m[num_cols].ffill().bfill()

    # Zero-voltage rows are offline periods → drop for modelling
    m_active = m[m['VL1'] > 50].copy().reset_index(drop=True)
    print(f"   Active (VL1>50V) rows: {len(m_active):,}  ({len(m_active)/len(m)*100:.1f}%)")

    # IQR cap on obvious sensor spikes (OTI sometimes reads 245 °C – physically impossible)
    for col in ['OTI', 'WTI', 'VL1','VL2','VL3','IL1','IL2','IL3']:
        q1, q3 = m_active[col].quantile(0.01), m_active[col].quantile(0.99)
        iqr = q3 - q1
        m_active[col] = m_active[col].clip(q1 - 3*iqr, q3 + 3*iqr)

    # ════════════════════════════════════════════════════════════
    # C. FEATURE ENGINEERING
    # ════════════════════════════════════════════════════════════
    print("\nC. Engineering features …")

    d = m_active.copy()

    # Thermal
    d['temp_differential']    = d['WTI'] - d['OTI']        # winding over oil rise
    d['thermal_stress']       = d['OTI'] / (d['ATI'] + 1)  # oil temp relative to ambient

    # Voltage balance
    V_mean = (d['VL1'] + d['VL2'] + d['VL3']) / 3
    d['voltage_imbalance_pct'] = (d[['VL1','VL2','VL3']].std(axis=1) / (V_mean + 1e-9)) * 100

    # Current balance
    I_mean = (d['IL1'] + d['IL2'] + d['IL3']) / 3
    d['current_imbalance_pct'] = (d[['IL1','IL2','IL3']].std(axis=1) / (I_mean + 1e-9)) * 100

    # Power quality
    d['total_active_kw']    = d['WL1'] + d['WL2'] + d['WL3']
    d['total_reactive_kvar'] = d['RVAL1'] + d['RVAL2'] + d['RVAL3']
    d['load_factor']        = d['KW'] / (d['KVA'] + 1e-9)

    # THD composite (harmonic distortion)
    d['THDV_avg'] = (d['THDVL1'] + d['THDVL2'] + d['THDVL3']) / 3
    d['THDI_avg'] = (d['THDIL1'] + d['THDIL2'] + d['THDIL3']) / 3

    # Oil Level health (OLI 38=low, 100=full)
    d['oil_level_low'] = (d['OLI'] < 50).astype(int)

    # Time features
    d['hour']  = d['DeviceTimeStamp'].dt.hour
    d['month'] = d['DeviceTimeStamp'].dt.month
    d['day_of_week'] = d['DeviceTimeStamp'].dt.dayofweek

    print(f"   Features after engineering: {d.shape[1]}")

    # ════════════════════════════════════════════════════════════
    # D. FAULT LABELLING  (rule-based, IEC/IEEE thresholds)
    # ════════════════════════════════════════════════════════════
    print("\nD. Labelling faults …")

    def assign_fault(row):
        # Thermal fault: OTI > 80°C or winding-oil differential > 20°C
        if row['OTI'] > 80 or row['temp_differential'] > 20:
            return 1
        # Electrical fault: voltage imbalance > 3% or high THD voltage > 3%
        if row['voltage_imbalance_pct'] > 3.0 or row['THDV_avg'] > 3.0:
            return 2
        # Mechanical / oil fault: low oil level or high current imbalance
        if row['oil_level_low'] == 1 or row['current_imbalance_pct'] > 50:
            return 3
        return 0

    d['fault_label'] = d.apply(assign_fault, axis=1)

    dist = d['fault_label'].value_counts().sort_index()
    for lbl, cnt in dist.items():
        print(f"   {FAULT_NAMES[lbl]:15s}: {cnt:5,}  ({cnt/len(d)*100:.1f}%)")

    # ════════════════════════════════════════════════════════════
    # E. EDA PLOTS
    # ════════════════════════════════════════════════════════════
    print("\nE. Generating EDA plots …")

    d['fault_name'] = d['fault_label'].map(dict(enumerate(FAULT_NAMES)))

    # ── E1: Time-series overview ──────────────────────────────────────────────────
    fig, axes = plt.subplots(4, 1, figsize=(18, 14), sharex=True)
    ts_plots = [
        ('OTI',    'Oil Temperature (°C)',    '#e74c3c'),
        ('KW',     'Active Power (kW)',       '#3498db'),
        ('Avg_PF', 'Avg Power Factor',        '#2ecc71'),
        ('OLI',    'Oil Level Indicator (%)', '#f39c12'),
    ]
    for ax, (col, ylabel, color) in zip(axes, ts_plots):
        ax.plot(d['DeviceTimeStamp'], d[col], color=color, linewidth=0.5, alpha=0.8)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_facecolor('#f9f9f9')

    axes[0].set_title('Transformer IoT Sensor Overview — Jun 2019 to Apr 2020',
                    fontsize=14, fontweight='bold')
    axes[-1].set_xlabel('Date')
    plt.tight_layout()
    plt.savefig(f'{OUT}/R01_timeseries_overview.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── E2: Fault label distribution ─────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    counts = d['fault_name'].value_counts().reindex(FAULT_NAMES)
    axes[0].bar(counts.index, counts.values, color=FAULT_COLORS, edgecolor='white', linewidth=1.5)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 20, f'{v:,}\n({v/len(d)*100:.1f}%)', ha='center', fontsize=9, fontweight='bold')
    axes[0].set_title('Fault Class Distribution (Real Data)', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('Count')

    # Monthly fault breakdown
    monthly = d.groupby([d['DeviceTimeStamp'].dt.to_period('M'), 'fault_name']).size().unstack(fill_value=0)
    monthly.index = monthly.index.astype(str)
    monthly[FAULT_NAMES].plot(kind='bar', ax=axes[1], color=FAULT_COLORS, edgecolor='white')
    axes[1].set_title('Monthly Fault Distribution', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Month'); axes[1].set_ylabel('Count')
    axes[1].legend(title='Fault', fontsize=9)
    axes[1].tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig(f'{OUT}/R02_fault_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── E3: Temperature profiles ──────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    temp_features = ['OTI', 'ATI', 'temp_differential']
    temp_labels   = ['Oil Temp (°C)', 'Ambient Temp (°C)', 'Winding-Oil Differential (°C)']
    for ax, feat, lbl in zip(axes, temp_features, temp_labels):
        sns.boxplot(data=d, x='fault_name', y=feat, order=FAULT_NAMES,
                    palette=FAULT_COLORS, ax=ax, linewidth=1.2)
        ax.set_title(lbl, fontsize=12, fontweight='bold')
        ax.set_xlabel('')
        ax.tick_params(axis='x', rotation=15)
    fig.suptitle('Temperature Analysis by Fault Class', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/R03_temperature_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── E4: Voltage & current per phase ──────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for i, (col, lbl) in enumerate(zip(['VL1','VL2','VL3','IL1','IL2','IL3'],
                                        ['V L1 (V)','V L2 (V)','V L3 (V)',
                                        'I L1 (A)','I L2 (A)','I L3 (A)'])):
        ax = axes[i//3][i%3]
        sns.violinplot(data=d, x='fault_name', y=col, order=FAULT_NAMES,
                    palette=FAULT_COLORS, ax=ax, inner='quartile', linewidth=0.8)
        ax.set_title(lbl, fontsize=11, fontweight='bold')
        ax.set_xlabel('')
        ax.tick_params(axis='x', rotation=15)
    fig.suptitle('Per-Phase Voltage & Current by Fault Class', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/R04_voltage_current_per_phase.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── E5: Power Factor & THD ────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, feat, lbl in zip(axes,
                            ['Avg_PF',    'THDV_avg',   'THDI_avg'],
                            ['Avg Power Factor', 'THD Voltage (%)', 'THD Current (%)']):
        sns.violinplot(data=d, x='fault_name', y=feat, order=FAULT_NAMES,
                    palette=FAULT_COLORS, ax=ax, inner='box', linewidth=0.8)
        ax.set_title(lbl, fontsize=12, fontweight='bold')
        ax.set_xlabel('')
        ax.tick_params(axis='x', rotation=15)
    fig.suptitle('Power Quality Indicators by Fault Class', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/R05_power_quality.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── E6: Active & reactive power ───────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, feat, lbl in zip(axes, ['KW', 'KVAR'], ['Active Power (kW)', 'Reactive Power (kVAr)']):
        for lbl_id, color, name in zip([0,1,2,3], FAULT_COLORS, FAULT_NAMES):
            sub = d[d['fault_label'] == lbl_id]
            ax.scatter(sub['DeviceTimeStamp'], sub[feat], c=color, label=name,
                    alpha=0.25, s=4)
        ax.set_title(lbl, fontsize=12, fontweight='bold')
        ax.set_xlabel('Date'); ax.set_ylabel(lbl)
        ax.legend(fontsize=8, markerscale=3)
        ax.grid(alpha=0.2)
    fig.suptitle('Active & Reactive Power Timeline — Coloured by Fault',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/R06_power_timeline.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── E7: Correlation heatmap (engineered features) ────────────────────────────
    eng_cols = ['OTI','ATI','temp_differential','thermal_stress',
                'VL1','IL1','voltage_imbalance_pct','current_imbalance_pct',
                'Avg_PF','THDV_avg','THDI_avg','KW','KVAR','load_factor',
                'OLI','FRQ','fault_label']
    fig, ax = plt.subplots(figsize=(14, 12))
    corr = d[eng_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, ax=ax, linewidths=0.4, annot_kws={'size': 7})
    ax.set_title('Feature Correlation Matrix (Real Data)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/R07_correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("   All EDA plots saved.")

    # ════════════════════════════════════════════════════════════
    # F. MODELLING
    # ════════════════════════════════════════════════════════════
    print("\nF. Training models on real data …")

    FEATURE_COLS = [
        'OTI', 'ATI', 'WTI', 'OLI',
        'VL1', 'VL2', 'VL3', 'IL1', 'IL2', 'IL3',
        'Avg_PF', 'FRQ', 'THDV_avg', 'THDI_avg',
        'KW', 'KVA', 'KVAR', 'load_factor',
        'temp_differential', 'thermal_stress',
        'voltage_imbalance_pct', 'current_imbalance_pct',
        'hour', 'month'
    ]

    df_model = d[FEATURE_COLS + ['fault_label']].dropna()
    X = df_model[FEATURE_COLS]
    y = df_model['fault_label']

    print(f"   Modelling dataset: {X.shape}")
    print(f"   Class distribution: {y.value_counts().to_dict()}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=300, max_depth=15,
                                                    class_weight='balanced', random_state=42, n_jobs=-1),
        'XGBoost':             XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                            eval_metric='mlogloss', random_state=42, n_jobs=-1),
        'Neural Network (MLP)':MLPClassifier(hidden_layer_sizes=(128,64,32), max_iter=500,
                                            early_stopping=True, random_state=42),
    }

    results = {}
    cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cv_f1  = cross_val_score(model, X_scaled, y, cv=cv_splitter,
                                scoring='f1_weighted', n_jobs=-1)
        results[name] = {
            'model':     model,
            'y_pred':    y_pred,
            'accuracy':  accuracy_score(y_test, y_pred),
            'f1':        f1_score(y_test, y_pred, average='weighted'),
            'cv_mean':   cv_f1.mean(),
            'cv_std':    cv_f1.std(),
            'cm':        confusion_matrix(y_test, y_pred),
        }
        print(f"   {name:25s}  Acc={results[name]['accuracy']:.4f}  "
            f"F1={results[name]['f1']:.4f}  CV={cv_f1.mean():.4f}±{cv_f1.std():.4f}")

    # Save artefacts
    joblib.dump(scaler,       f'{MDL}/real_scaler.pkl')
    joblib.dump(FEATURE_COLS, f'{MDL}/real_features.pkl')
    joblib.dump(results,      f'{MDL}/real_results.pkl')
    np.save(f'{MDL}/real_X_test.npy', X_test)
    np.save(f'{MDL}/real_y_test.npy', y_test.values)

    best_name  = max(results, key=lambda n: results[n]['f1'])
    best_model = results[best_name]['model']
    joblib.dump(best_model, f'{MDL}/real_best_model.pkl')
    print(f"\n   Best model: {best_name}  (F1={results[best_name]['f1']:.4f})")

    # ── F1: Confusion matrices ────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.flatten()
    for i, (name, r) in enumerate(results.items()):
        cm = r['cm']
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
        annot  = np.array([[f"{v}\n({p:.1f}%)" for v, p in zip(rv, rp)]
                        for rv, rp in zip(cm, cm_pct)])
        sns.heatmap(cm, annot=annot, fmt='', cmap='Blues',
                    xticklabels=FAULT_NAMES, yticklabels=FAULT_NAMES,
                    ax=axes[i], linewidths=0.5)
        axes[i].set_title(f'{name}\nAcc={r["accuracy"]:.4f}  F1={r["f1"]:.4f}',
                        fontsize=11, fontweight='bold')
        axes[i].set_ylabel('True'); axes[i].set_xlabel('Predicted')
    fig.suptitle('Confusion Matrices — Real Transformer Data', fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(f'{OUT}/R08_confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── F2: Model comparison ──────────────────────────────────────────────────────
    short = ['LR', 'RF', 'XGB', 'MLP']
    metrics_keys = ['accuracy', 'f1', 'cv_mean']
    metrics_lbls = ['Accuracy', 'F1 Score', 'CV F1']
    x = np.arange(len(metrics_keys))
    width = 0.2
    bar_colors = ['#3498db','#2ecc71','#e74c3c','#f39c12']

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (name, color, s) in enumerate(zip(results.keys(), bar_colors, short)):
        vals = [results[name][k] for k in metrics_keys]
        ax.bar(x + i*width, vals, width, label=s, color=color, alpha=0.85, edgecolor='white')
    ax.set_xticks(x + width*1.5); ax.set_xticklabels(metrics_lbls)
    ax.set_ylim(0.5, 1.05); ax.set_ylabel('Score')
    ax.set_title('Model Performance — Real Transformer Data', fontsize=13, fontweight='bold')
    ax.legend(title='Model'); ax.grid(axis='y', alpha=0.3)
    ax.axhline(0.9, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    plt.tight_layout()
    plt.savefig(f'{OUT}/R09_model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── F3: Feature importance (RF) ───────────────────────────────────────────────
    rf_model = results['Random Forest']['model']
    rf_imp   = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS).sort_values()

    fig, ax = plt.subplots(figsize=(10, 10))
    colors_imp = ['#e74c3c' if v > rf_imp.median() else '#3498db' for v in rf_imp.values]
    ax.barh(rf_imp.index, rf_imp.values, color=colors_imp, alpha=0.85, edgecolor='white')
    ax.set_title('Random Forest Feature Importance (Real Data)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Importance Score')
    ax.axvline(rf_imp.median(), color='gray', linestyle='--', alpha=0.6, label='Median')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{OUT}/R10_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── F4: ROC curves ────────────────────────────────────────────────────────────
    y_bin = label_binarize(y_test, classes=[0,1,2,3])
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, name in zip(axes, ['Random Forest', 'XGBoost']):
        y_prob = results[name]['model'].predict_proba(X_test)
        for j, (fname, color) in enumerate(zip(FAULT_NAMES, FAULT_COLORS)):
            fpr, tpr, _ = roc_curve(y_bin[:, j], y_prob[:, j])
            auc = roc_auc_score(y_bin[:, j], y_prob[:, j])
            ax.plot(fpr, tpr, color=color, linewidth=2, label=f'{fname} (AUC={auc:.3f})')
        ax.plot([0,1],[0,1],'k--', linewidth=1, alpha=0.4)
        ax.set_title(f'ROC Curves — {name}', fontsize=12, fontweight='bold')
        ax.set_xlabel('FPR'); ax.set_ylabel('TPR'); ax.legend(loc='lower right', fontsize=9)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUT}/R11_roc_curves.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("   All model plots saved.")

    # ── Classification reports ────────────────────────────────────────────────────
    print("\n--- Classification Reports ---")
    for name, r in results.items():
        print(f"\n{name}")
        print(classification_report(y_test, r['y_pred'], target_names=FAULT_NAMES))

    # ════════════════════════════════════════════════════════════
    # G. INFERENCE DEMO on real sensor snapshots
    # ════════════════════════════════════════════════════════════
    print("\nG. Inference on real sensor snapshots …")

    # function that creates all the engineered variables and uses the best model to predict the fault type and probability
    def predict(raw: dict) -> dict:
        row = pd.DataFrame([raw])
        row['THDV_avg'] = (row['THDVL1']+row['THDVL2']+row['THDVL3'])/3
        row['THDI_avg'] = (row['THDIL1']+row['THDIL2']+row['THDIL3'])/3
        row['temp_differential']     = row['WTI'] - row['OTI']
        row['thermal_stress']        = row['OTI'] / (row['ATI'] + 1)
        V_m = (row['VL1']+row['VL2']+row['VL3'])/3
        I_m = (row['IL1']+row['IL2']+row['IL3'])/3
        row['voltage_imbalance_pct'] = row[['VL1','VL2','VL3']].std(axis=1) / (V_m+1e-9)*100
        row['current_imbalance_pct'] = row[['IL1','IL2','IL3']].std(axis=1) / (I_m+1e-9)*100
        row['load_factor']           = row['KW'] / (row['KVA']+1e-9)
        X_in = scaler.transform(row[FEATURE_COLS])
        pred = best_model.predict(X_in)[0]
        prob = best_model.predict_proba(X_in)[0]
        return {'fault': FAULT_NAMES[pred],
                'confidence': f'{max(prob)*100:.1f}%',
                'probs': {FAULT_NAMES[i]: f'{p*100:.1f}%' for i,p in enumerate(prob)}}

    # Pull 4 real rows from the dataset — one per class
    demos = []
    for lbl in [0,1,2,3]:
        row = d[d['fault_label']==lbl].iloc[10].to_dict()
        demos.append((FAULT_NAMES[lbl], row))

    base_fields = ['OTI','WTI','ATI','OLI','VL1','VL2','VL3','IL1','IL2','IL3',
                'Avg_PF','FRQ','THDVL1','THDVL2','THDVL3','THDIL1','THDIL2','THDIL3',
                'KW','KVA','KVAR','hour','month']

    for true_label, row in demos:
        snap = {k: row.get(k, 0) for k in base_fields}
        res  = predict(snap)
        status = "✓ CORRECT" if res['fault'] == true_label else "✗ WRONG"
        print(f"  True={true_label:15s}  Pred={res['fault']:15s}  "
            f"Conf={res['confidence']}  {status}")

    print("\n" + "="*62)
    print("PIPELINE COMPLETE ✓")
    print("="*62)