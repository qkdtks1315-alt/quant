import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import product

def backtest(
        df,
        buy_threshold=0.03,
        sell_threshold=0.03,
        buy_fraction=0.3,
        sell_fraction=0.5,
        initial_cash=10_000_000,
        fee=0.0005
):
    cash = initial_cash
    shares = 0.0

    wealth_history =[]
    position_history = []

    # Step 4: Trade diagnostics
    cash_history = []
    shares_history = []
    trade_history = []
    turnover_history = []
    fee_history = []

    prices = df['종가'].values
    deviations = df['deviation'].values

    for i in range(len(df)):

        price = prices[i]

        trade = 'HOLD'
        turnover = 0.0
        transaction_fee = 0.0

        # USe the previous day's signal
        if i > 0:
            signal = deviations[i -1]

            # Buy
            if signal <= -buy_threshold and cash > 0:

                amount = cash * buy_fraction

                quantity = amount / (price * (1 + fee))

                turnover = quantity * price
                transaction_fee = turnover * fee

                shares += quantity
                cash -= amount

                trade = 'BUY'

            # Sell    
            elif signal >= sell_threshold and shares > 0:

                quantity = shares * sell_fraction

                turnover = quantity * price
                transaction_fee = turnover * fee

                cash += turnover - transaction_fee
                shares -= quantity

                trade = 'SELL'

        wealth = cash + shares * price

        wealth_history.append(wealth)
        position_history.append(shares * price / wealth)

        # Record diagnostics
        cash_history.append(cash)
        shares_history.append(shares)
        trade_history.append(trade)
        turnover_history.append(turnover)
        fee_history.append(transaction_fee)
    
    return pd.DataFrame({
        'wealth': wealth_history,
        'position': position_history,
        'cash': cash_history,
        'shares': shares_history,
        'trade': trade_history,
        'turnover': turnover_history,
        'fee': fee_history
    }, index=df.index)

def calculate_metrics(wealth):

    returns = wealth.pct_change().dropna()

    total_return = wealth.iloc[-1] / wealth.iloc[0] - 1

    years = (wealth.index[-1] - wealth.index[0]).days / 365.25

    cagr = (1 + total_return) ** (1 / years) - 1

    drawdown = wealth / wealth.cummax() - 1
    mdd = drawdown.min()

    volatility = returns.std()

    sharpe = (
        np.sqrt(252) * returns.mean() / volatility
        if volatility > 0 else np.nan
    )

    # Step 3: Calmar ratio
    calmar = (
        cagr / abs(mdd)
        if mdd < 0 else np.nan
    )

    return total_return, cagr, mdd, sharpe, calmar

def calculate_diagnostics(result):
    buy_count = (result['trade'] == 'BUY').sum()
    sell_count = (result['trade'] == 'SELL').sum()
    total_trades = buy_count + sell_count
    average_exposure = result['position'].mean()
    invested_days = (result['position'] > 0).sum()
    cash_days = (result['position'] == 0).sum()
    invested_ratio = invested_days / len(result)
    cash_ratio = cash_days / len(result)
    total_turnover = result['turnover'].sum()
    turnover_ratio = (total_turnover / result['wealth'].mean())
    total_fees = result['fee'].sum()

    return {
        'buy_count': buy_count,
        'sell_count': sell_count,
        'total_trades': total_trades,
        'average_exposure': average_exposure,
        'invested_days': invested_days,
        'cash_days': cash_days,
        'invested_ratio': invested_ratio,
        'cash_ratio': cash_ratio,
        'total_turnover': total_turnover,
        'turnover_ratio': turnover_ratio,
        'total_fees': total_fees
    }

def print_diagnostics(name, result):
    d = calculate_diagnostics(result)
    print(f'\n=== {name}: Diganostics ===')

    print(f"Buy count: {d['buy_count']}")
    print(f"Sell count: {d['sell_count']}")
    print(f"Total trades: {d['total_trades']}")

    print(f"Average exposure: {d['average_exposure']:.2%}")

    print(f"Invested days: {d['invested_days']}")
    print(f"Cash days: {d['cash_days']}")

    print(f"Invested ratio: {d['invested_ratio']:.2%}")
    print(f"Cash ratio: {d['cash_ratio']:.2%}")

    print(f"Total turnover: {d['total_turnover']:,.0f} KRW")
    print(f"Turnover ratio: {d['turnover_ratio']:.2%}")
    print(f"Total fees: {d['total_fees']:,.0f} KRW")
    
def optimize_strategy(df):

    buy_thresholds = np.arange(1, 21) / 100
    sell_thresholds = np.arange(1, 31) / 100

    buy_fractions = np.arange(1, 11) / 10
    sell_fractions = np.arange(1, 11) / 10

    records = []

    combinations = product(
        buy_thresholds,
        sell_thresholds,
        buy_fractions,
        sell_fractions
    )

    n_combinations = (
        len(buy_thresholds) * len(sell_thresholds) * len(buy_fractions) * len(sell_fractions)
    )

    for i, (a, b , fb, fs) in enumerate(combinations):

        result = backtest(
            df,
            buy_threshold=a,
            sell_threshold=b,
            buy_fraction=fb,
            sell_fraction=fs
        )

        total_return, cagr, mdd, sharpe, calmar = \
            calculate_metrics(result['wealth'])

        records.append({
            'buy_threshold': a,
            'sell_threshold': b,
            'buy_fraction': fb,
            'sell_fraction': fs,
            'total_return': total_return,
            'cagr': cagr,
            'mdd': mdd,
            'sharpe': sharpe,
            'calmar': calmar
        })

        if (i + 1) % 1000 == 0:
            print(f'Progress: {i+1}/{n_combinations}')

    result = pd.DataFrame(records)

    return result.sort_values(
        'cagr',
        ascending=False
    ).reset_index(drop=True)

def print_metrics(name, wealth):

    total, cagr, mdd, sharpe, calmar = \
        calculate_metrics(wealth)

    print(f'\n === {name} ===')
    print(f'Total return: {total:.2%}')
    print(f'CAGR: {cagr:.2%}')
    print(f'MDD: {mdd:.2%}')
    print(f'Sharpe ratio: {sharpe:.3f}')
    print(f'Calmar ratio: {calmar:.3f}')

def select_best(optimization, objective):

    valid = optimization.dropna(subset=[objective])

    if valid.empty:
        raise ValueError(f'No results for {objective}')

    best = valid.loc[valid[objective].idxmax()]

    return best

def main():

    df = pd.read_csv(
        'data/kodex200.csv',
        index_col=0,
        parse_dates=True
    ).sort_index()

    df['ma20'] = df['종가'].rolling(20).mean()

    df['deviation'] = (df['종가'] / df['ma20'] - 1)

    df = df.dropna()

    # Train-test split
    split = int(len(df) * 0.7)

    train = df.iloc[:split]
    test = df.iloc[split:]

    print('\n=== Training Period ===')
    print(train.index[0], '~', train.index[-1])

    print('\n=== Test Period ===')
    print(test.index[0], '~', test.index[-1])

    # Grid search
    '''
    optimization = optimize_strategy(train)

    optimization.to_csv(
        'optimization_results.csv', index=False
    )
    '''
    optimization = pd.read_csv('optimization_results.csv')
    # Objective functions
    objectives = ['cagr', 'sharpe', 'calmar']

    test_results = {}

    for objective in objectives:
        best = select_best(optimization,
                           objective)
        print(f'\n=== OPtimal Parameters: {objective.upper()} ===')
        
        print(f'Buy threshold: {best['buy_threshold']:.2%}')
        print(f'Sell threshold: {best['sell_threshold']:.2%}')
        print(f'Buy fraction: {best['buy_fraction']:.2%}')
        print(f'Sell fraction: {best['sell_fraction']:.2%}')

        # Training performance
        train_result = backtest(
            train,
            buy_threshold=best['buy_threshold'],
            sell_threshold=best['sell_threshold'],
            buy_fraction=best['buy_fraction'],
            sell_fraction=best['sell_fraction']
        )

        print_metrics(
            f'{objective.upper()} Optimization: Train',
            train_result['wealth']
        )

        print_diagnostics(
            f'{objective.upper()} Optimization: Train',
            train_result
        )

        # Test performance
        test_result = backtest(
            test,
            buy_threshold=best['buy_threshold'],
            sell_threshold=best['sell_threshold'],
            buy_fraction=best['buy_fraction'],
            sell_fraction=best['sell_fraction']
        )

        test_results[objective] = test_result

        print_metrics(
            f'{objective.upper()} Optimization: Test',
            test_result['wealth']
        )

        print_diagnostics(
            f'{objective.upper()} Optimization: Test',
            test_result
        )

        # Extract actual trades
        trades = test_result[
            test_result['trade'] != 'HOLD'
        ]

        print(f'\n=== {objective.upper()} Trade History ===')

        print(trades.to_string())

        trades.to_csv(
            f'trade_history_{objective},csv'
        )

    # Benchmark
    benchmark = (
            10_000_000 * test['종가'] / test['종가'].iloc[0]
    )

    print_metrics('Buy and Hold', benchmark)

    # Portfolio value
    plt.figure(figsize=(12, 6))

    for objective in objectives:

        plt.plot(
            test_results[objective]['wealth'],
            label=f'{objective.upper()} Optimization'
        )

    plt.plot(
        benchmark,
        label='Buy and Hold',
        linestyle='--'
    )

    plt.title('Risk-Adjusted Strategy Comparison')
    plt.xlabel('Date')
    plt.ylabel('Portfolio Value (KRW)')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    # Stock allocation
    plt.figure(figsize=(12, 5))

    for objective in objectives:

        plt.plot(
            test_results[objective]['position'] * 100,
            label=f'{objective.upper()} Optimization'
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