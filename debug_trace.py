import math

# Simulate the current code logic
box_size = 10.0
reversal = 2.0
threshold = reversal * box_size  # 20.0
begin_price = 1000.0
iopen_price = begin_price
iclose_price = begin_price
trend = 0

def process_tick(price):
    global trend, iclose_price
    
    # Simulate what happens in the initial phase (trend == 0)
    dist = abs(begin_price - price)
    
    print(f"Step: price={price}, dist={dist}, threshold={threshold}")
    
    # Check if we're still at the initial level
    if begin_price == iclose_price and iclose_price == iopen_price:
        print(f"  -> In pre-breakout state (all prices equal)")
        
        if dist >= threshold:
            print(f"  -> BREAKOUT triggered! dist={dist} >= {threshold}")
            
            # Set iclose for breakout
            distance_to_advance = math.floor(abs(price - begin_price) / box_size) * box_size
            up = price >= begin_price
            sign = 1 if up else -1
            
            if distance_to_advance > box_size:
                # Multi-box jump
                print(f"  -> Multi-box jump detected")
                iclose_price = price
                st = begin_price + math.floor(abs(price - begin_price) / box_size) * box_size
                tmp = math.floor(iclose_price / box_size) * box_size
            else:
                # Single-box case
                print(f"  -> Single-box case")
                iclose_price = price + sign * box_size if up else price - sign * box_size
                st = begin_price + 1 * box_size
                tmp = math.floor(iclose_price / box_size) * box_size
            
            trend = sign
            print(f"  -> After breakout: iclose={iclose_price}, st={st}, tmp={tmp}, trend={trend}")
        else:
            print(f"  -> No breakout yet, dist={dist} < {threshold}")
    elif begin_price == iopen_price and abs(price - iclose_price) < box_size:
        # This is the "just broke out" state
        print(f"  -> In post-breakout accumulation state (iclose != begin)")
        
        if price >= begin_price:
            new_iclose = price - 0.001
        else:
            new_iclose = price + 0.001
        
        iclose_price = new_iclose
        print(f"  -> Updated iclose to {iclose_price}")
    else:
        print(f"  -> Would call _trend_step")
    
    return trend, iclose_price

# Process the test sequence
print("=== Initial State ===")
print(f"begin_price={begin_price}, iopen_price={iopen_price}, iclose_price={iclose_price}, trend={trend}")
print()

for price in [1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0, 1080.0]:
    trend, iclose = process_tick(price)

print(f"\nFinal: trend={trend}, iclose={iclose}")
