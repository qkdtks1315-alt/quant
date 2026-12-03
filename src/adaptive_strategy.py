import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from market_regime import detect_regime
from mean_reversion import (backtest, print_metrics, print_diagnostics)

def backtest_adaptive(
        df,
        buy_threshold=0.03,
        sell_threshold=0.03,
        buy_fraction=0.3,
        sell_fraction=0.5,
        initial_cash=10_000_000,
        fee=0.0005,
        strategy='adaptive'
):
    cash = initial_cash
    shares = 0.0

    wealth_history =[]
    position_history = []
    cash_history = []
    shares_history = []
    trade_history = []
    turnover_history = []
    fee_history = []
    regime_history = []

    prices = df['종가'].values
    deviations = df['deviation'].values
    regimes = df['regime'].values

    for i in range(len(df)):

        price = prices[i]

        trade = 'HOLD'
        turnover = 0.0
        transaction_fee = 0.0

        buy_ratio = 0.0
        sell_ratio = 0.0

        regime = 'NONE'

        if i > 0:

            # Previous day's information
            regime = regimes[i - 1]
            signal = deviations[i - 1]

            # Bull market
            if regime == 'BULL':
                buy_ratio = 1.0

            # Bear market
            elif regime == 'BEAR':
                sell_ratio = 1.0

            # Sideways market
            elif regime == 'SIDEWAYS':
                if strategy == 'adaptive':
                    if signal <= -buy_threshold:
                        buy_ratio = buy_fraction
                    elif signal >= sell_threshold:
                        sell_ratio = sell_fraction

            # Execute buy
            if buy_ratio > 0 and cash > 0:
                amount = cash * buy_ratio

                quantity = amount / (price * (1 + fee))

                turnover = quantity * price
                transaction_fee = turnover * fee

                shares += quantity
                cash -= amount

                trade = 'BUY'

            # Execute sell
            elif sell_ratio > 0 and shares > 0:
                quantity = shares * sell_ratio

                turnover = quantity * price
                transaction_fee = turnover * fee

                cash += turnover - transaction_fee
                shares -= quantity

                trade = 'SELL'

        wealth = cash + shares * price

        wealth_history.append(wealth)
        position_history.append(shares * price / wealth)

        cash_history.append(cash)
        shares_history.append(shares)
        trade_history.append(trade)
        turnover_history.append(turnover)
        fee_history.append(transaction_fee)
        regime_history.append(regime)

    return pd.DataFrame({
        'wealth': wealth_history,
        'position': position_history,
        'cash': cash_history,
        'shares': shares_history,
        'trade': trade_history,
        'turnover': turnover_history,
        'fee': fee_history,
        'regime': regime_history
    }, index=df.index)

def buy_and_hold(df,
                 initial_cash=10_000_000,
                 fee=0.0005):
    prices = df['종가'].values
    shares = initial_cash / (prices[1] * (1 + fee))
    wealth = shares * prices
    wealth[0] = initial_cash

    return pd.Series(wealth,
                     index=df.index,
                     name='wealth')

def main():
    df = pd.read_csv(
        'data/kodex200.csv',
        index_col=0,
        parse_dates=True
    ).sort_index()

    # Mean reversion indicators
    df['ma20'] = df['종가'].rolling(20).mean()

    df['deviation'] = (df['종가'] / df['ma20'] - 1)

    # Market regime detection
    df = detect_regime(df)

    df = df.dropna()

    # Preserve the previous test period
    train = df.loc[df.index < '2024-07-30']
    test = df.loc[df.index >= '2024-07-30']

    print('\n=== Training Period ===')
    print(train.index[0], '~', train.index[-1])

    print('\n=== Test Period ===')
    print(test.index[0], '~', test.index[-1])

    # Market regime statistics
    print('\n=== Test Market Regimes ===')
    print(
        test['regime'].value_counts(
            normalize=True
        ).to_string()
    )

    # Strategy 1: Mean reversion
    mr_result = backtest(
        test,
        buy_threshold=0.03,
        sell_threshold=0.03,
        buy_fraction=0.3,
        sell_fraction=0.5
    )

    # Strategy 2: Trend following
    trend_result = backtest_adaptive(
        test,
        strategy='trend'
    )

    # Strategy 3: Adaptive strategy
    adaptive_result = backtest_adaptive(
        test,
        buy_threshold=0.03,
        sell_threshold=0.03,
        buy_fraction=0.3,
        sell_fraction=0.5,
        strategy='adaptive'
    )

    # Strategy 4: Buy and hold
    benchmark = buy_and_hold(test)

    results = {
        'Mean Reversion': mr_result,
        'Trend Following': trend_result,
        'Adaptive Strategy': adaptive_result
    }

    # Performance comparison
    for name, result in results.items():

        print_metrics(name, result['wealth'])

        print_diagnostics(name, result)

    print_metrics('Buy and Hold', benchmark)

    # Adaptive trade history
    trades = adaptive_result[
        adaptive_result['trade'] != 'HOLD'
    ]

    print('\n=== Adaptive Trade History ===')

    print(trades.to_string())

    trades.to_csv('trade_history_adaptive.csv')

    # Portfolio value comparison
    plt.figure(figsize=(14, 6))

    for name, result in results.items():

        plt.plot(result['wealth'], label=name)

    plt.plot(benchmark, label='Buy and Hold', linestyle='--')

    plt.title('Trading Strategy Comparison')
    plt.xlabel('Date')
    plt.ylabel('Portfolio Value (KRW)')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    # Stock allocation comparison
    plt.figure(figsize=(12, 5))
    
    for name, result in results.items():

        plt.plot(
            result['position'] * 100,
            label=name
        )

    plt.title('Stock Allocation Comparison')
    plt.xlabel('Date')
    plt.ylabel('Stock Allocation (%)')
    plt.ylim(0, 105)
    plt.grid()
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()