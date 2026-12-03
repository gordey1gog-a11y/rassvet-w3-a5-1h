import sys
from feature_reductions import main
from path_inputs import run
if __name__=='__main__':
    symbol=sys.argv[1]
    main(symbol,strict=True)
    run(symbol)
