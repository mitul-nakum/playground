import sys
sys.path.insert(0, '.')

from renko_mtrend_indicator import RenkoMtrendIndicator, Tick

if __name__ == "__main__":
    prices = [1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0]
    
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    
    print("=" * 80)
    print("Processing first tick (price=1000):")
    print("=" * 80)
    
    for i in range(len(prices)):
        price = prices[i]
        
        if i == 0:
            tick = Tick(timestamp=i, price=price)
            sig = ind.process(tick)
            print(f"\n--- Tick {i} (first_tick={tick.timestamp==0}) ---")
            print(f"After process() on first tick:")
            print(f"  begin_price={ind.begin_price}")
            print(f"  iclose_price={ind.iclose_price}")
            print(f"  iopen_price={ind.iopen_price}")
            print(f"  trend={ind.trend}")
            print(f"  brick_count={ind.brick_count}")
            
        else:
            tick = Tick(timestamp=i, price=price)
            print(f"\n--- Tick {i} (price={price}) ---")
            print(f"Before process():")
            print(f"  begin_price={ind.begin_price}")
            print(f"  iclose_price={ind.iclose_price}")
            print(f"  iopen_price={ind.iopen_price}")
            dist = abs(ind.begin_price - price)
            print(f"  dist from begin={dist:.1f}, reversal_thresh={2*ind.box_size}")
            
            sig = ind.process(tick)
            
            print(f"After process():")
            print(f"  brick_count={ind.brick_count}")
