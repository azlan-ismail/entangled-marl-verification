#!/bin/sh
# Runs Storm on every exported model and prints its result next to the expected value.
# Usage (inside the Storm container or any shell with Storm):  sh run_all.sh

echo "game_n2_noise00_exact  expected 0.05296893"
storm --explicit game_n2_noise00_exact.tra game_n2_noise00_exact.lab --prop 'P=? [ F<=20 "overload" ]' | grep -i 'result'
echo
echo "game_n2_noise00_peragent  expected 0.84839439"
storm --explicit game_n2_noise00_peragent.tra game_n2_noise00_peragent.lab --prop 'P=? [ F<=20 "overload" ]' | grep -i 'result'
echo
echo "game_n2_noise05_exact  expected 0.09617133"
storm --explicit game_n2_noise05_exact.tra game_n2_noise05_exact.lab --prop 'P=? [ F<=20 "overload" ]' | grep -i 'result'
echo
echo "game_n2_noise05_peragent  expected 0.84839439"
storm --explicit game_n2_noise05_peragent.tra game_n2_noise05_peragent.lab --prop 'P=? [ F<=20 "overload" ]' | grep -i 'result'
echo
echo "game_n3_noise00_exact  expected 0.00000000"
storm --explicit game_n3_noise00_exact.tra game_n3_noise00_exact.lab --prop 'P=? [ F<=20 "overload" ]' | grep -i 'result'
echo
echo "game_n3_noise00_peragent  expected 0.84839439"
storm --explicit game_n3_noise00_peragent.tra game_n3_noise00_peragent.lab --prop 'P=? [ F<=20 "overload" ]' | grep -i 'result'
echo
echo "game_n3_noise05_exact  expected 0.00642873"
storm --explicit game_n3_noise05_exact.tra game_n3_noise05_exact.lab --prop 'P=? [ F<=20 "overload" ]' | grep -i 'result'
echo
echo "game_n3_noise05_peragent  expected 0.84839439"
storm --explicit game_n3_noise05_peragent.tra game_n3_noise05_peragent.lab --prop 'P=? [ F<=20 "overload" ]' | grep -i 'result'
echo
echo "game_n4_noise00_exact  expected 0.00000000"
storm --explicit game_n4_noise00_exact.tra game_n4_noise00_exact.lab --prop 'P=? [ F<=20 "overload" ]' | grep -i 'result'
echo
echo "game_n4_noise00_peragent  expected 0.84839439"
storm --explicit game_n4_noise00_peragent.tra game_n4_noise00_peragent.lab --prop 'P=? [ F<=20 "overload" ]' | grep -i 'result'
echo
echo "game_n4_noise05_exact  expected 0.01399998"
storm --explicit game_n4_noise05_exact.tra game_n4_noise05_exact.lab --prop 'P=? [ F<=20 "overload" ]' | grep -i 'result'
echo
echo "game_n4_noise05_peragent  expected 0.84839439"
storm --explicit game_n4_noise05_peragent.tra game_n4_noise05_peragent.lab --prop 'P=? [ F<=20 "overload" ]' | grep -i 'result'
echo
echo "queue_load08_exact  expected 0.48401769"
storm --explicit queue_load08_exact.tra queue_load08_exact.lab --prop 'P=? [ F<=200 "overflow" ]' | grep -i 'result'
echo
echo "queue_load08_peragent  expected 0.46290514"
storm --explicit queue_load08_peragent.tra queue_load08_peragent.lab --prop 'P=? [ F<=200 "overflow" ]' | grep -i 'result'
echo
