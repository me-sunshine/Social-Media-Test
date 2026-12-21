.PHONY: install doctor watch render render-all test clean-output

install:
	pip install -r requirements.txt && pip install -e . && pvg doctor --download-models

doctor:
	pvg doctor

watch:
	pvg watch

# make render P=product-001
render:
	pvg render $(P)

render-all:
	pvg render --all

test:
	pytest -q

clean-output:
	rm -rf output/*/ && touch output/.gitkeep
