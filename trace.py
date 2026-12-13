import sys
from renko_mtrend_indicator import RenkoMtrendIndicator, Tick

if __name__ == "__main__":
    # Test case: prices [1000, 1010, 1020, ... 1080]
    prices = [1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0, 1080.0]
    
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    
    print("=" * 70)
    print("Tracing each tick:")
    print("=" * 70)
    
    for i in range(len(prices)):
        price = prices[i]
        vol = 1
        tick = Tick(i, float(price), vol)
        
        print(f'\n--- Tick {i} (price={price}) ---')
        
        if i == 0:
            print('Before processing:')
            print(f'  begin_price={ind.begin_price}, iclose_price={ind.iclose_price}')
        
        # Check conditions BEFORE calling process()
        dist = abs(ind.begin_price - price)
        reversal_thresh = ind.box_size * ind.reversal
        print(f'  Conditions before process():')
        print(f'    dist={dist:.1f}, reversal_thresh={reversal_thresh}')
        if i > 0:
            print(f'    prev_close_plus_one_box condition check would happen...')
        
        ind.process(tick)
        
        if i < len(prices) - 1:
            continue
        
        print('\nFINAL RESULTS:')
        print(f'  Expected: brick_count=8, begin_price=1000.0, iclose_price=1080.0')
        print(f'  Got:      brick_count={ind.brick_count}, begin_price={ind.begin_price:.2f}, iclose_price={ind.iclose_price:.4f}')
        print(f'  trend={ind.trend} (expected 1)')
