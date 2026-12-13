#!/bin/sh
# Runs PRISM on every model. Usage: sh run_all.sh   (set PRISM=/path/to/bin/prism if needed)
PRISM="${PRISM:-prism}"

echo "game_n2_noise00_exact  expected 0.05296893"
"$PRISM" -importtrans game_n2_noise00_exact.tra -importlabels game_n2_noise00_exact.lab -dtmc overload20.props | grep '^Result'
echo
echo "game_n2_noise00_peragent  expected 0.84839439"
"$PRISM" -importtrans game_n2_noise00_peragent.tra -importlabels game_n2_noise00_peragent.lab -dtmc overload20.props | grep '^Result'
echo
echo "game_n2_noise05_exact  expected 0.09617133"
"$PRISM" -importtrans game_n2_noise05_exact.tra -importlabels game_n2_noise05_exact.lab -dtmc overload20.props | grep '^Result'
echo
echo "game_n2_noise05_peragent  expected 0.84839439"
"$PRISM" -importtrans game_n2_noise05_peragent.tra -importlabels game_n2_noise05_peragent.lab -dtmc overload20.props | grep '^Result'
echo
echo "game_n3_noise00_exact  expected 0.00000000"
"$PRISM" -importtrans game_n3_noise00_exact.tra -importlabels game_n3_noise00_exact.lab -dtmc overload20.props | grep '^Result'
echo
echo "game_n3_noise00_peragent  expected 0.84839439"
"$PRISM" -importtrans game_n3_noise00_peragent.tra -importlabels game_n3_noise00_peragent.lab -dtmc overload20.props | grep '^Result'
echo
echo "game_n3_noise05_exact  expected 0.00642873"
"$PRISM" -importtrans game_n3_noise05_exact.tra -importlabels game_n3_noise05_exact.lab -dtmc overload20.props | grep '^Result'
echo
echo "game_n3_noise05_peragent  expected 0.84839439"
"$PRISM" -importtrans game_n3_noise05_peragent.tra -importlabels game_n3_noise05_peragent.lab -dtmc overload20.props | grep '^Result'
echo
echo "game_n4_noise00_exact  expected 0.00000000"
"$PRISM" -importtrans game_n4_noise00_exact.tra -importlabels game_n4_noise00_exact.lab -dtmc overload20.props | grep '^Result'
echo
echo "game_n4_noise00_peragent  expected 0.84839439"
"$PRISM" -importtrans game_n4_noise00_peragent.tra -importlabels game_n4_noise00_peragent.lab -dtmc overload20.props | grep '^Result'
echo
echo "game_n4_noise05_exact  expected 0.01399998"
"$PRISM" -importtrans game_n4_noise05_exact.tra -importlabels game_n4_noise05_exact.lab -dtmc overload20.props | grep '^Result'
echo
echo "game_n4_noise05_peragent  expected 0.84839439"
"$PRISM" -importtrans game_n4_noise05_peragent.tra -importlabels game_n4_noise05_peragent.lab -dtmc overload20.props | grep '^Result'
echo
echo "queue_load08_exact  expected 0.48401769"
"$PRISM" -importtrans queue_load08_exact.tra -importlabels queue_load08_exact.lab -dtmc overflow200.props | grep '^Result'
echo
echo "queue_load08_peragent  expected 0.46290514"
"$PRISM" -importtrans queue_load08_peragent.tra -importlabels queue_load08_peragent.lab -dtmc overflow200.props | grep '^Result'
echo
