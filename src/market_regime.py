import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def detect_regime(
        df,
        short_window=20,
        long_window=60,
        slope_window=20,
        threshold=0.02
):
    df = df.copy()

    # Moving averages
    df['ma_short'] = (
        df['종가'].rolling(short_window).mean()
    )

    df['ma_long'] = (
        df['종가'].rolling(long_window).mean()
    )

    # Relative distance
    df['ma_distance'] = (
        df['ma_short'] / df['ma_long'] -1
    )

    # Long-term trend
    df['ma_slope'] = (
        df['ma_long'].pct_change(slope_window)
    )

    df = df.dropna(
        subset = ['ma_distance', 'ma_slope'].copy()

    )

    # Bull market
    bull = ((df['ma_distance'] > threshold)
            & (df['ma_slope'] > 0)
    )

    # Bear market
    bear = ((df['ma_distance'] < -threshold)
            & (df['ma_slope'] < 0)
    )

    # Market regime classification
    df['regime'] = np.select(
        [bull, bear],
        ['BULL', 'BEAR'],
        default= 'SIDEWAYS'
    )

    return df

def print_regime_statistics(df):
    counts = df['regime'].value_counts()
    ratios = df['regime'].value_counts(normalize=True)

    print('\n=== Market Regime Statistics ===')

    for regime in ['BULL', 'BEAR', 'SIDEWAYS']:

        count = counts.get(regime, 0)
        ratio = ratios.get(regime, 0)

        print(f'{regime}: {count} days ({ratio:.2%})')

def plot_regime(df):
    
    plt.figure(figsize=(14, 6))
    
    plt.plot(df.index,
             df['종가'],
             color='black',
             linewidth=1,
             label='KODEX 200')

    colors = {'BULL': 'green',
              'BEAR': 'red',
              'SIDEWAYS': 'gray'}

    for regime, color in colors.items():

        subset = df[df['regime'] == regime]

        plt.scatter(subset.index,
                    subset['종가'],
                    color=color,
                    s=8,
                    label=regime)

    plt.title('KODEX 200 Market Regime Detection')
    plt.xlabel('Date')
    plt.ylabel('Price (KRW)')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

def main():

    df = pd.read_csv('data/kodex200.csv',
                     index_col=0,
                     parse_dates=True).sort_index()

    result = detect_regime(df)
    print_regime_statistics(result)
    print('\n=== Recent Market Regimes ===')

    print(
        result[
            ['종가', 'ma_short', 'ma_long', 'ma_distance', 'ma_slope', 'regime']
        ].tail(20).to_string()
    )

    plot_regime(result)

if __name__ == '__main__':
    main()