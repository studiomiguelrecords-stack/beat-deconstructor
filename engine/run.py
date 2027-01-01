"""Starts the engine. The plugin calls: env\\Scripts\\python.exe -I run.py <command> ..."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from beatdecon.main import main
sys.exit(main(sys.argv[1:]))
