import time
import os
import pandas
import sys

sys.stdout = open('output.txt', 'w')
print('test')
i = 0
while i < 20:
    time.sleep(1)
    print(f"{i} ciao bel")
    i+=1
print(os.listdir('./'))

