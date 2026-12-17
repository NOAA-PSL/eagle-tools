from types import SimpleNamespace
from unittest import mock

import pandas as pd
import pytest

from eagle.tools import inference

T0 = pd.Timestamp("2023-01-01T06")


@pytest.fixture
def config(tmp_path):
    return {
        "checkpoint_path": "model.ckpt",
        "input_dataset_kwargs": {"dataset": "in.zarr"},
        "output_path": str(tmp_path),
        "lead_time": 24,
    }


def test_create_anemoi_config_defaults(config):
    result, paths = inference.create_anemoi_config(T0, config)

    fname = f"{config['output_path']}/2023-01-01T06.24h.nc"
    assert result == {
        "checkpoint": "model.ckpt",
        "date": "2023-01-01T06",
        "lead_time": 24,
        "input": {"dataset": {"dataset": "in.zarr"}},
        "runner": "default",
        "device": "cuda",
        "precision": None,
        "output": {"netcdf": {"path": fname}},
    }
    assert paths == [fname]


def test_create_anemoi_config_tee_member_lam_and_variables(config):
    config |= {
        "output_format": "tee",
        "tee": ["zarr", "grib"],
        "extract_lam": True,
        "vars_to_drop": ("t2m",),
        "grib_template": {"encoding": {"centre": 7}},
        "patch_metadata": {"a": 1},
    }

    result, paths = inference.create_anemoi_config(T0, config, member=3)

    stem = f"{config['output_path']}/2023-01-01T06.24h.member003.lam"
    assert paths == [f"{stem}.zarr", f"{stem}.grib"]
    assert result["patch_metadata"] == {"a": 1}
    assert result["output"] == {
        "extract_lam": {
            "output": {
                "tee": [
                    {"zarr": {"store": f"{stem}.zarr", "variables": {"drop": ["t2m"]}}},
                    {"grib": {"path": f"{stem}.grib", "variables": {"drop": ["t2m"]}, "encoding": {"centre": 7}}},
                ]
            }
        }
    }


def test_create_anemoi_config_selects_variables(config):
    result, _ = inference.create_anemoi_config(T0, config | {"vars_of_interest": ["t2m"]})

    assert result["output"]["netcdf"]["variables"] == {"select": ["t2m"]}


def test_create_anemoi_config_rejects_select_and_drop(config):
    with pytest.raises(ValueError, match="Cannot specify both"):
        inference.create_anemoi_config(T0, config | {"vars_of_interest": ["a"], "vars_to_drop": ["b"]})


@pytest.mark.parametrize(
    ("env", "cfg", "rank", "seed"),
    [
        ({"ANEMOI_BASE_SEED": "7", "SLURM_JOB_ID": "5000"}, {}, 0, 7000),  # ANEMOI first, <1000 scaled
        ({"SLURM_JOB_ID": "5000"}, {}, 2, 15000),  # offset by rank + 1
        ({"ANEMOI_BASE_SEED": "7"}, {"base_seed": 2000}, 1, 4000),  # config wins
    ],
)
def test_seed_rank(monkeypatch, env, cfg, rank, seed):
    for key in ("ANEMOI_BASE_SEED", "SLURM_JOB_ID"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    with mock.patch.object(inference.torch, "manual_seed") as manual_seed:
        inference._seed_rank(SimpleNamespace(rank=rank), cfg)

    manual_seed.assert_called_once_with(seed)


def test_seed_rank_warns_and_skips_without_seed(monkeypatch, caplog):
    for key in ("ANEMOI_BASE_SEED", "SLURM_JOB_ID"):
        monkeypatch.delenv(key, raising=False)

    with mock.patch.object(inference.torch, "manual_seed") as manual_seed:
        inference._seed_rank(SimpleNamespace(rank=0), {})

    manual_seed.assert_not_called()
    assert "No base seed found" in caplog.text


@pytest.fixture
def runner():
    with (
        mock.patch.object(inference, "RunConfiguration") as run_config,
        mock.patch.object(inference, "create_runner") as create_runner,
    ):
        create_runner.return_value = SimpleNamespace(model="model", execute=mock.Mock())
        yield SimpleNamespace(load=run_config.load, create=create_runner, instance=create_runner.return_value)


def test_load_model_once_uses_printer_output(config, runner):
    assert inference._load_model_once(config | {"start_date": "2023-01-01"}) == "model"

    loaded = runner.load.call_args.args[0]
    assert loaded["output"] == "printer"
    assert loaded["date"] == "2023-01-01T00"


def test_run_forecast_injects_preloaded_model(config, runner):
    inference.run_forecast(T0, config, preloaded_model="preloaded")

    runner.instance.execute.assert_called_once_with()
    assert runner.instance.model == "preloaded"


@pytest.mark.parametrize(("existing", "overwrite", "runs"), [(["zarr", "nc"], False, False), (["nc"], False, True), (["zarr", "nc"], True, True)])
def test_run_forecast_skips_only_when_all_outputs_exist(config, runner, tmp_path, existing, overwrite, runs):
    config |= {"output_format": "tee", "tee": ["zarr", "netcdf"], "overwrite_existing": overwrite}
    for ext in existing:
        (tmp_path / f"2023-01-01T06.24h.{ext}").touch()

    inference.run_forecast(T0, config)

    assert runner.instance.execute.called == runs


def test_main_rejects_mpi_with_parallel_runner():
    with pytest.raises(ValueError, match="Cannot combine use_mpi"):
        inference.main({"topo": None, "use_mpi": True, "runner": "parallel"})


@pytest.mark.parametrize(
    ("rank", "n_members", "calls"),
    [
        (1, 1, [("2023-01-02", None), ("2023-01-04", None)]),
        (0, 2, [(d, m) for d in ("2023-01-01", "2023-01-03", "2023-01-05") for m in (0, 1)]),
    ],
)
def test_main_strides_dates_across_ranks(rank, n_members, calls):
    topo = SimpleNamespace(rank=rank, size=2, barrier=mock.Mock())
    config = {"topo": topo, "use_mpi": True, "start_date": "2023-01-01", "end_date": "2023-01-05", "freq": "1D",
              "n_members": n_members}

    with (
        mock.patch.object(inference, "_load_model_once", return_value="model"),
        mock.patch.object(inference, "_seed_rank") as seed_rank,
        mock.patch.object(inference, "run_forecast") as run_forecast,
    ):
        inference.main(config)

    seed_rank.assert_called_once_with(topo, config)
    assert [(c.kwargs["init_date"], c.kwargs["member"]) for c in run_forecast.call_args_list] == [
        (pd.Timestamp(d), m) for d, m in calls
    ]
    assert all(c.kwargs["preloaded_model"] == "model" for c in run_forecast.call_args_list)
    topo.barrier.assert_called_once_with()
