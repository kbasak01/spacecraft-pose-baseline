PY ?= python

.PHONY: smoke labels cache cache-hil train evaluate export bench tables figures lint

smoke:           ## train the keypoint network for one epoch on assets/sample (CPU, no dataset)
	$(PY) scripts/train.py --config configs/keypoint_a1.yaml --smoke

labels:          ## 2D keypoints and boxes for every split
	$(PY) scripts/build_keypoint_labels.py

cache:           ## crop cache for training and validation, about 6 GB
	$(PY) scripts/build_crop_cache.py --domain synthetic --split train
	$(PY) scripts/build_crop_cache.py --domain synthetic --split validation

cache-hil:       ## crop cache of the test domains, only for the evaluation with ground-truth boxes
	$(PY) scripts/build_crop_cache.py --domain lightbox --split test --allow-eval-domain
	$(PY) scripts/build_crop_cache.py --domain sunlamp --split test --allow-eval-domain

train:           ## all seven models, one after the other
	for run in detector keypoint_a0 keypoint_a1 keypoint_a2 \
	    direct_regression_a0 direct_regression_a1 direct_regression_a2; do \
	  $(PY) scripts/train.py --config configs/$$run.yaml || exit 1; \
	done

evaluate:        ## every trained model on every domain
	for domain in synthetic lightbox sunlamp; do \
	  $(PY) scripts/evaluate.py --config configs/detector.yaml --domain $$domain \
	    --checkpoint runs/detector/best.pt || exit 1; \
	  for run in keypoint_a0 keypoint_a1 keypoint_a2; do \
	    [ -f runs/$$run/best.pt ] || continue; \
	    for crop in gt_crop pipeline_gt_crop; do \
	      $(PY) scripts/evaluate.py --config configs/$$run.yaml --domain $$domain \
	        --checkpoint runs/$$run/best.pt --crop-source $$crop || exit 1; \
	    done; \
	    $(PY) scripts/evaluate.py --config configs/$$run.yaml --domain $$domain \
	      --checkpoint runs/$$run/best.pt --crop-source predicted_crop \
	      --detector-checkpoint runs/detector/best.pt || exit 1; \
	  done; \
	  for run in direct_regression_a0 direct_regression_a1 direct_regression_a2; do \
	    [ -f runs/$$run/best.pt ] || continue; \
	    $(PY) scripts/evaluate.py --config configs/$$run.yaml --domain $$domain \
	      --checkpoint runs/$$run/best.pt || exit 1; \
	  done; \
	done

export:          ## ONNX graphs in fp32 and fp16, compared with PyTorch (needs CUDA)
	for run in detector keypoint_a1 keypoint_a2 direct_regression_a1; do \
	  $(PY) scripts/export_onnx.py --config configs/$$run.yaml \
	    --checkpoint runs/$$run/best.pt --out exports/$$run.onnx --fp16 --verify || exit 1; \
	done

bench:           ## latency of the exported models and of the pipeline (needs CUDA and TensorRT)
	$(PY) scripts/bench_onnx.py --all --budget-frames 64

tables:          ## results/TABLES.md
	$(PY) scripts/make_tables.py

figures:         ## assets/*.png and the demo GIF (the GIF needs the dataset)
	$(PY) scripts/make_figures.py

lint:
	ruff check src scripts
	ruff format --check src scripts
