import sys
sys.path.insert(0, '.')

from renko_mtrend_indicator import RenkoMtrendIndicator, Tick
import math

def make_ticks(prices: list, volumes: list):
    ticks = []
    for price, vol in zip(prices, volumes):
        ticks.append(Tick(price, float(vol)))
    return ticks

if __name__ == "__main__":
    # Test case: prices [1000, 1010, 1020, ... 1080]
    prices = [1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0, 1080.0]
    vols = [1, 1, 1, 1, 1, 1, 1, 1, 1]
    
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    
    print("=" * 80)
    print("Tracing each tick:")
    print("=" * 80)
    
    for i in range(len(prices)):
        price = prices[i]
        vol = float(vols[i])
        tick = Tick(price, vol)
        
        if i == 0:
            print(f'\n--- Tick {i} (price={price}, FIRST TICK - calls _initial_breakout) ---')
        else:
            print(f'\n--- Tick {i} (price={price}) ---')
            print(f'Before process():')
            print(f'  begin_price={ind.begin_price:.2f}')
            print(f'  iclose_price={ind.iclose_price:.2f}')
            print(f'  iopen_price={ind.iopen_price:.2f}')
            dist = abs(ind.begin_price - price)
            reversal_thresh = ind.box_size * ind.reversal
            print(f'  dist={dist:.2f}, reversal_thresh={reversal_thresh}')
            if dist >= reversal_thresh:
                print(f'  >>> Would trigger initial breakout!')
        
        ind.process(tick)
        
        if i < len(prices) - 1:
            continue
        
        print('\nFINAL RESULTS:')
        print(f'  Expected: brick_count=8, begin_price=1000.0, iclose_price=1080.0')
        print(f'  Got:      brick_count={ind.brick_count}, begin_price={ind.begin_price:.2f}, iclose_price={ind.iclose_price:.2f}')
