import sys
# Force reload
if 'renko_mtrend_indicator' in sys.modules:
    del sys.modules['renko_mtrend_indicator']

from renko_mtrend_indicator import RenkoMtrendIndicator, Tick

if __name__ == "__main__":
    ticks = []
    for t in [1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0, 1080.0]:
        ticks.append(Tick(0, t, 1))
    
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    
    for i, t in enumerate(ticks):
        print(f"Processing tick {i} @ price={t.price}, trend before={ind.trend}")
        
        if ind.trend == 0:
            dist = abs(ind.begin_price - t.price)
            
            if dist < ind.box_size * ind.reversal:
                if ind.begin_price == ind.iclose_price and ind.iclose_price == ind.iopen_price:
                    print(f"  -> Return early (initial state guard)")
                    continue
                print(f"  -> dist={dist} >= threshold, checking one-box boundary")

            num_bricks = int(dist / ind.box_size)
            up = t.price >= ind.begin_price
            sign = 1 if up else -1
            
            at_one_box = abs(t.price - ind.begin_price - sign * ind.box_size) < 0.001
            
            if at_one_box and num_bricks == 1:
                print(f"  -> Return early (at one-box boundary)")
                continue
            
            print(f"  -> Initial breakout triggered! dist={dist}, num_bricks={num_bricks}, sign={sign}")
        else:
            print(f"  -> trend != 0, going to else branch")
        
        ind.process(t)
    
    print("\n=== FINAL ===")
    print(f"brick_count={ind.brick_count}, trend={ind.trend}")
