@echo off
rem Runs PRISM on every model. Usage: run_all.bat
rem If prism is not on the PATH, first run:  set PRISM=C:\path\to\prism\bin\prism.bat
if "%PRISM%"=="" set PRISM=prism

echo game_n2_noise00_exact  expected 0.05296893
call "%PRISM%" -importtrans game_n2_noise00_exact.tra -importlabels game_n2_noise00_exact.lab -dtmc overload20.props | findstr /B "Result"
echo.
echo game_n2_noise00_peragent  expected 0.84839439
call "%PRISM%" -importtrans game_n2_noise00_peragent.tra -importlabels game_n2_noise00_peragent.lab -dtmc overload20.props | findstr /B "Result"
echo.
echo game_n2_noise05_exact  expected 0.09617133
call "%PRISM%" -importtrans game_n2_noise05_exact.tra -importlabels game_n2_noise05_exact.lab -dtmc overload20.props | findstr /B "Result"
echo.
echo game_n2_noise05_peragent  expected 0.84839439
call "%PRISM%" -importtrans game_n2_noise05_peragent.tra -importlabels game_n2_noise05_peragent.lab -dtmc overload20.props | findstr /B "Result"
echo.
echo game_n3_noise00_exact  expected 0.00000000
call "%PRISM%" -importtrans game_n3_noise00_exact.tra -importlabels game_n3_noise00_exact.lab -dtmc overload20.props | findstr /B "Result"
echo.
echo game_n3_noise00_peragent  expected 0.84839439
call "%PRISM%" -importtrans game_n3_noise00_peragent.tra -importlabels game_n3_noise00_peragent.lab -dtmc overload20.props | findstr /B "Result"
echo.
echo game_n3_noise05_exact  expected 0.00642873
call "%PRISM%" -importtrans game_n3_noise05_exact.tra -importlabels game_n3_noise05_exact.lab -dtmc overload20.props | findstr /B "Result"
echo.
echo game_n3_noise05_peragent  expected 0.84839439
call "%PRISM%" -importtrans game_n3_noise05_peragent.tra -importlabels game_n3_noise05_peragent.lab -dtmc overload20.props | findstr /B "Result"
echo.
echo game_n4_noise00_exact  expected 0.00000000
call "%PRISM%" -importtrans game_n4_noise00_exact.tra -importlabels game_n4_noise00_exact.lab -dtmc overload20.props | findstr /B "Result"
echo.
echo game_n4_noise00_peragent  expected 0.84839439
call "%PRISM%" -importtrans game_n4_noise00_peragent.tra -importlabels game_n4_noise00_peragent.lab -dtmc overload20.props | findstr /B "Result"
echo.
echo game_n4_noise05_exact  expected 0.01399998
call "%PRISM%" -importtrans game_n4_noise05_exact.tra -importlabels game_n4_noise05_exact.lab -dtmc overload20.props | findstr /B "Result"
echo.
echo game_n4_noise05_peragent  expected 0.84839439
call "%PRISM%" -importtrans game_n4_noise05_peragent.tra -importlabels game_n4_noise05_peragent.lab -dtmc overload20.props | findstr /B "Result"
echo.
echo queue_load08_exact  expected 0.48401769
call "%PRISM%" -importtrans queue_load08_exact.tra -importlabels queue_load08_exact.lab -dtmc overflow200.props | findstr /B "Result"
echo.
echo queue_load08_peragent  expected 0.46290514
call "%PRISM%" -importtrans queue_load08_peragent.tra -importlabels queue_load08_peragent.lab -dtmc overflow200.props | findstr /B "Result"
echo.
