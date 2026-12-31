.PHONY: all verify clean

all:
	python run_all.py

verify: all
	python verify_outputs.py

clean:
	rm -rf output/*.csv figures/*.png
