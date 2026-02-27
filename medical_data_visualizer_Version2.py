import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. Import data from medical_examination.csv and assign it to the df variable.
df = pd.read_csv('medical_examination.csv')

# 2. Add an overweight column to the data.
df['BMI'] = df['weight'] / ((df['height'] / 100) ** 2)
df['overweight'] = df['BMI'].apply(lambda x: 1 if x > 25 else 0)

# 3. Normalize cholesterol and gluc, making 0 always good and 1 always bad.
df['cholesterol'] = df['cholesterol'].apply(lambda x: 0 if x == 1 else 1)
df['gluc'] = df['gluc'].apply(lambda x: 0 if x == 1 else 1)

# 4. Draw the Categorical Plot in the draw_cat_plot function.
def draw_cat_plot():
    # 5. Create a DataFrame for catplot using pd.melt with values from cholesterol, gluc, smoke, alco, active, overweight.
    df_cat = pd.melt(
        df,
        id_vars=['cardio'],
        value_vars=['cholesterol', 'gluc', 'smoke', 'alco', 'active', 'overweight']
    )

    # 6. Group and reformat data in df_cat to split it by cardio and show counts of each feature.
    df_cat = df_cat.groupby(['cardio', 'variable', 'value']).size().reset_index(name='total')

    # 7. Convert the data into long format and create a chart showing value counts using sns.catplot.
    cat = sns.catplot(
        data=df_cat,
        kind='bar',
        x='variable',
        y='total',
        hue='value',
        col='cardio'
    )

    # 8. Get the figure for the output and store it in the fig variable.
    fig = cat.fig
    # Do not modify the next two lines.
    return fig

# 9. Draw the Heat Map in the draw_heat_map function.
def draw_heat_map():
    # 10. Clean the data in df_heat variable by filtering out incorrect segments.
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 11. Calculate the correlation matrix.
    corr = df_heat.corr()

    # 12. Generate mask for upper triangle.
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 13. Set up matplotlib figure.
    fig, ax = plt.subplots(figsize=(12, 8))

    # 14. Plot the correlation matrix using sns.heatmap.
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".1f",
        center=0,
        vmax=0.3,
        vmin=-0.3,
        linewidths=.5,
        cbar_kws={"shrink": .5}
    )

    # Do not modify the next two lines.
    return fig