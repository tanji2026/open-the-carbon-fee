#!/usr/bin/env python3
"""
碳開來看｜Open the Carbon Fee（新北示範版）
2020 至 2024 年（5 年）新北市 29 行政區日最高溫網格彙整腳本

輸入檔案（預設放於目前工作目錄，可用參數覆蓋）：
  - 觀測_日資料_新北市_最高溫_2020.csv 至 2024.csv
  - TOWN_MOI_1140318.shp（須與 .shx、.dbf、.prj、.CPG 同目錄）

輸出檔案：
  - data-pipeline/interim/ntpc_29_heat_2020_2024.csv（29 區 5 年彙整與排名變動）
  - data-pipeline/interim/ntpc_29_heat_2020_2024_by_year.csv（145 列 = 29 區 × 5 年）
  - public/data/ntpc_29_heat_2020_2024.json（含 meta 與 29 區及各年巢狀明細）

說明：
  - 原始 CSV 未標註發布機關、授權條款與座標系統，程式不自行補填，並於 JSON meta 設為 null。
  - 若環境的 fiona 無法正常讀取 Shapefile，會自動改用內建純 Python 二進位解析器讀取標準 .shp/.shx/.dbf。
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from scipy.stats import spearmanr
from shapely.geometry import MultiPolygon, Point, Polygon


def _read_dbf(path: Path, encoding: str = "utf-8") -> pd.DataFrame:
    data = path.read_bytes()
    _, _, _, _, num_records, header_len, record_len = struct.unpack("<BBBBIHH", data[:12])
    fields, pos = [], 32
    while data[pos] != 0x0D:
        name = data[pos : pos + 11].split(b"\x00", 1)[0].decode("ascii")
        fields.append((name, chr(data[pos + 11]), data[pos + 16], data[pos + 17]))
        pos += 32
    rows, offset = [], header_len
    for _ in range(num_records):
        rec = data[offset : offset + record_len]
        offset += record_len
        if rec[0:1] == b"*":
            continue
        rpos, row = 1, {}
        for name, ftype, flen, fdec in fields:
            val = rec[rpos : rpos + flen].decode(encoding).strip()
            rpos += flen
            if ftype == "N":
                row[name] = int(val) if (fdec == 0 and val) else (float(val) if val else None)
            else:
                row[name] = val
        rows.append(row)
    return pd.DataFrame(rows)


def _ring_signed_area(coords) -> float:
    s = 0.0
    for i in range(len(coords) - 1):
        s += coords[i][0] * coords[i + 1][1] - coords[i + 1][0] * coords[i][1]
    return 0.5 * s


def _read_shp_polygons(shp_path: Path):
    data = shp_path.read_bytes()
    file_code, _, _, _, _, _, file_len_words = struct.unpack(">7i", data[:28])
    if file_code != 9994 or file_len_words * 2 != len(data):
        raise ValueError(f"無效的 Shapefile 標頭或長度：{shp_path}")
    geoms, pos = [], 100
    while pos < len(data):
        _, clen_words = struct.unpack(">2i", data[pos : pos + 8])
        rs = pos + 8
        re = rs + clen_words * 2
        st = struct.unpack("<i", data[rs : rs + 4])[0]
        if st == 0:
            geoms.append(None)
        elif st == 5:
            np_parts, n_pts = struct.unpack("<2i", data[rs + 36 : rs + 44])
            parts = list(struct.unpack(f"<{np_parts}i", data[rs + 44 : rs + 44 + 4 * np_parts]))
            poff = rs + 44 + 4 * np_parts
            raw_pts = struct.unpack(f"<{2 * n_pts}d", data[poff : poff + 16 * n_pts])
            pts = [(raw_pts[2 * i], raw_pts[2 * i + 1]) for i in range(n_pts)]
            parts.append(n_pts)
            rings = [pts[parts[i] : parts[i + 1]] for i in range(np_parts)]
            outers, holes = [], []
            for r in rings:
                (outers if _ring_signed_area(r) < 0 else holes).append(Polygon(r))
            if not holes:
                geom = outers[0] if len(outers) == 1 else MultiPolygon(outers)
            else:
                outer_holes = [[] for _ in outers]
                order = sorted(range(len(outers)), key=lambda i: outers[i].area)
                for h in holes:
                    rp = h.representative_point()
                    for oi in order:
                        if outers[oi].contains(rp):
                            outer_holes[oi].append(h.exterior.coords)
                            break
                polys = [Polygon(outers[i].exterior.coords, outer_holes[i]) for i in range(len(outers))]
                geom = polys[0] if len(polys) == 1 else MultiPolygon(polys)
            geoms.append(geom)
        else:
            raise ValueError(f"不支援的幾何類型代碼：{st}")
        pos = re
    return geoms


def load_town_boundaries(shp_path: Path) -> gpd.GeoDataFrame:
    try:
        return gpd.read_file(shp_path, encoding="utf-8")
    except Exception:
        dbf_path = shp_path.with_suffix(".dbf")
        prj_path = shp_path.with_suffix(".prj")
        crs = CRS.from_wkt(prj_path.read_text(encoding="utf-8").strip())
        return gpd.GeoDataFrame(_read_dbf(dbf_path), geometry=_read_shp_polygons(shp_path), crs=crs)


def load_year_csv(csv_path: Path, year: int) -> tuple[pd.DataFrame, list[str], int, list[str]]:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    raw_ncols = len(df.columns)
    df.columns = [str(c).strip() for c in df.columns]
    dropped: list[str] = []
    if df.columns[-1].startswith("Unnamed:") and df[df.columns[-1]].isna().all():
        dropped.append(df.columns[-1])
        df = df.iloc[:, :-1].copy()
    date_cols = [c for c in df.columns if c not in ("LON", "LAT")]
    expected = pd.date_range(f"{year}-01-01", f"{year}-12-31").strftime("%Y%m%d").tolist()
    if date_cols != expected:
        raise ValueError(f"{year} 日期欄位與 {year}-01-01 至 {year}-12-31 不一致。")
    df["LON"] = df["LON"].round(6)
    df["LAT"] = df["LAT"].round(6)
    return df, date_cols, raw_ncols, dropped


def main() -> None:
    parser = argparse.ArgumentParser(description="彙整新北市 29 區 2020–2024 年（5 年）日最高溫網格")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--shp", type=Path, default=Path("TOWN_MOI_1140318.shp"))
    parser.add_argument("--years", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024])
    args = parser.parse_args()

    years = sorted(args.years)
    towns_all = load_town_boundaries(args.shp)
    ntpc = towns_all[towns_all["COUNTYNAME"] == "新北市"].sort_values("TOWNCODE").reset_index(drop=True)
    if len(ntpc) != 29:
        raise ValueError(f"新北市行政區數應為 29，實際為 {len(ntpc)}。")
    area_exact = ntpc.to_crs(epsg=3826).geometry.area / 1e6
    ntpc["area_km2"] = area_exact.round(2)

    dfs_aligned: dict[int, pd.DataFrame] = {}
    date_cols_map: dict[int, list[str]] = {}
    file_audit: dict[str, dict] = {}

    for y in years:
        csv_path = args.data_dir / f"觀測_日資料_新北市_最高溫_{y}.csv"
        df, dc, raw_ncols, dropped = load_year_csv(csv_path, y)
        pts = gpd.GeoDataFrame(
            df[["LON", "LAT"]].copy(),
            geometry=[Point(xy) for xy in zip(df["LON"], df["LAT"])],
            crs="EPSG:4326",
        ).to_crs(towns_all.crs)
        pts["grid_idx"] = np.arange(len(df))
        j = gpd.sjoin(pts, towns_all[["TOWNCODE", "COUNTYNAME", "TOWNNAME", "geometry"]], how="left", predicate="intersects")
        if int(j.duplicated(subset=["grid_idx"]).sum()) > 0:
            raise ValueError(f"{y} 年出現重複邊界命中。")

        ntpc_mask = j["COUNTYNAME"] == "新北市"
        other_mask = j["COUNTYNAME"].notna() & (~ntpc_mask)
        out_mask = j["COUNTYNAME"].isna()
        other_bd = dict(sorted(j.loc[other_mask, "COUNTYNAME"].value_counts().to_dict().items(), key=lambda kv: (-kv[1], kv[0])))

        file_audit[str(y)] = {
            "filename": csv_path.name,
            "bytes": int(csv_path.stat().st_size),
            "raw_columns": raw_ncols,
            "dropped_empty_trailing_columns": dropped,
            "day_count": len(dc),
            "total_grids": int(len(df)),
            "ntpc_29_grids": int(ntpc_mask.sum()),
            "other_county_grids": int(other_mask.sum()),
            "other_county_breakdown": other_bd,
            "outside_all_counties_grids": int(out_mask.sum()),
            "nan_count": int(np.isnan(df[dc].to_numpy(dtype=float)).sum()),
        }

        sub = df.loc[ntpc_mask].copy()
        sub["TOWNCODE"] = j.loc[ntpc_mask, "TOWNCODE"].astype(str).to_numpy()
        dfs_aligned[y] = sub.sort_values(["TOWNCODE", "LON", "LAT"]).reset_index(drop=True)
        date_cols_map[y] = dc

    ref_df = dfs_aligned[years[0]]
    for y in years[1:]:
        if not dfs_aligned[y][["TOWNCODE", "LON", "LAT"]].equals(ref_df[["TOWNCODE", "LON", "LAT"]]):
            raise ValueError(f"{y} 年新北市網格座標與 {years[0]} 年不一致。")

    by_year_rows = []
    by_year_map: dict[str, dict] = {str(t): {} for t in ntpc["TOWNCODE"]}
    ntpc_annual_summary = {}
    tc_to_name = dict(zip(ntpc["TOWNCODE"].astype(str), ntpc["TOWNNAME"].astype(str)))

    for y in years:
        sub = dfs_aligned[y]
        dc = date_cols_map[y]
        jc = [c for c in dc if c[4:6] in ("06", "07", "08")]
        tmat = sub[dc].to_numpy(dtype=float)
        jmat = sub[jc].to_numpy(dtype=float)
        mx_r, mx_c = np.unravel_index(np.argmax(tmat), tmat.shape)
        mn_r, mn_c = np.unravel_index(np.argmin(tmat), tmat.shape)

        monthly = {}
        for m in range(1, 13):
            mc = [c for c in dc if c[4:6] == f"{m:02d}"]
            mv = sub[mc].to_numpy(dtype=float)
            if int((mv >= 35.0).sum()) > 0 or m in (5, 6, 7, 8, 9, 10):
                monthly[f"{y}-{m:02d}"] = {
                    "grid_days_ge_35": int((mv >= 35.0).sum()),
                    "grid_days_ge_36": int((mv >= 36.0).sum()),
                    "grid_days_ge_37": int((mv >= 37.0).sum()),
                    "grid_days_ge_38": int((mv >= 38.0).sum()),
                    "max_c": round(float(mv.max()), 2),
                }

        ntpc_annual_summary[str(y)] = {
            "day_count": len(dc),
            "grid_mean_c": round(float(tmat.mean()), 2),
            "jja_grid_mean_c": round(float(jmat.mean()), 2),
            "max_c": {
                "value_c": round(float(tmat[mx_r, mx_c]), 4),
                "town_name": tc_to_name[sub.loc[mx_r, "TOWNCODE"]],
                "lon": float(sub.loc[mx_r, "LON"]),
                "lat": float(sub.loc[mx_r, "LAT"]),
                "date": f"{dc[mx_c][:4]}-{dc[mx_c][4:6]}-{dc[mx_c][6:8]}",
            },
            "min_c": {
                "value_c": round(float(tmat[mn_r, mn_c]), 4),
                "town_name": tc_to_name[sub.loc[mn_r, "TOWNCODE"]],
                "lon": float(sub.loc[mn_r, "LON"]),
                "lat": float(sub.loc[mn_r, "LAT"]),
                "date": f"{dc[mn_c][:4]}-{dc[mn_c][4:6]}-{dc[mn_c][6:8]}",
            },
            "total_grid_days_ge_35": int((tmat >= 35.0).sum()),
            "total_grid_days_ge_36": int((tmat >= 36.0).sum()),
            "total_grid_days_ge_37": int((tmat >= 37.0).sum()),
            "total_grid_days_ge_38": int((tmat >= 38.0).sum()),
            "monthly_may_to_oct": monthly,
        }

        for _, t_row in ntpc.iterrows():
            tcode = str(t_row["TOWNCODE"])
            mask = (sub["TOWNCODE"] == tcode).to_numpy()
            sa, sj = tmat[mask, :], jmat[mask, :]
            d35, d36, d37, d38 = [np.sum(sa >= thr, axis=1) for thr in (35.0, 36.0, 37.0, 38.0)]
            ddm = np.nanmean(sa, axis=0)
            rec_y = {
                "year": y,
                "TOWNCODE": tcode,
                "TOWNID": str(t_row["TOWNID"]),
                "TOWNNAME": str(t_row["TOWNNAME"]),
                "TOWNENG": str(t_row["TOWNENG"]),
                "area_km2": round(float(t_row["area_km2"]), 2),
                "grid_count": int(mask.sum()),
                "ann_mean_c": round(float(sa.mean()), 2),
                "jja_mean_c": round(float(sj.mean()), 2),
                "ann_max_c": round(float(sa.max()), 2),
                "days_ge_35_grid_mean": round(float(d35.mean()), 2),
                "days_ge_35_grid_min": int(d35.min()),
                "days_ge_35_grid_max": int(d35.max()),
                "days_ge_36_grid_mean": round(float(d36.mean()), 2),
                "days_ge_36_grid_min": int(d36.min()),
                "days_ge_36_grid_max": int(d36.max()),
                "days_ge_37_grid_mean": round(float(d37.mean()), 2),
                "days_ge_37_grid_max": int(d37.max()),
                "days_ge_38_grid_max": int(d38.max()),
                "days_ge_35_dist_daily_mean": int(np.sum(ddm >= 35.0)),
                "days_ge_36_dist_daily_mean": int(np.sum(ddm >= 36.0)),
            }
            by_year_rows.append(rec_y)
            by_year_map[tcode][str(y)] = {
                k: v for k, v in rec_y.items()
                if k not in ("year", "TOWNCODE", "TOWNID", "TOWNNAME", "TOWNENG", "area_km2", "grid_count")
            }

    by_year_df = pd.DataFrame(by_year_rows)
    all_mats = np.hstack([dfs_aligned[y][date_cols_map[y]].to_numpy(dtype=float) for y in years])
    jja_mats = np.hstack([dfs_aligned[y][[c for c in date_cols_map[y] if c[4:6] in ("06", "07", "08")]].to_numpy(dtype=float) for y in years])
    all_dates_flat = [f"{c[:4]}-{c[4:6]}-{c[6:8]}" for y in years for c in date_cols_map[y]]
    ref_tc = ref_df["TOWNCODE"].to_numpy()
    n_years = len(years)

    summary_rows = []
    for _, t_row in ntpc.iterrows():
        tcode = str(t_row["TOWNCODE"])
        mask = ref_tc == tcode
        sa, sj = all_mats[mask, :], jja_mats[mask, :]
        y_sub = by_year_df[by_year_df["TOWNCODE"] == tcode].sort_values("year")
        g35_yr = y_sub["days_ge_35_grid_mean"].to_numpy(dtype=float)
        g36_yr = y_sub["days_ge_36_grid_mean"].to_numpy(dtype=float)
        d35_tot = np.sum(sa >= 35.0, axis=1)
        d36_tot = np.sum(sa >= 36.0, axis=1)
        d37_tot = np.sum(sa >= 37.0, axis=1)
        d38_tot = np.sum(sa >= 38.0, axis=1)
        ddm_all = np.nanmean(sa, axis=0)
        _, mc = np.unravel_index(np.argmax(sa), sa.shape)
        rec = {
            "TOWNCODE": tcode,
            "TOWNID": str(t_row["TOWNID"]),
            "TOWNNAME": str(t_row["TOWNNAME"]),
            "TOWNENG": str(t_row["TOWNENG"]),
            "area_km2": round(float(t_row["area_km2"]), 2),
            "grid_count": int(mask.sum()),
            "ann_mean_c_5yr": round(float(sa.mean()), 2),
            "jja_mean_c_5yr": round(float(sj.mean()), 2),
            "max_c_5yr": round(float(sa.max()), 2),
            "max_c_date_5yr": all_dates_flat[mc],
            "days_ge_35_grid_mean_per_yr": round(float(d35_tot.mean() / n_years), 2),
            "days_ge_35_grid_yr_min": round(float(g35_yr.min()), 2),
            "days_ge_35_grid_yr_max": round(float(g35_yr.max()), 2),
            "days_ge_36_grid_mean_per_yr": round(float(d36_tot.mean() / n_years), 2),
            "days_ge_36_grid_yr_std": round(float(np.std(g36_yr, ddof=1)), 2),
            "days_ge_36_grid_yr_min": round(float(g36_yr.min()), 2),
            "days_ge_36_grid_yr_max": round(float(g36_yr.max()), 2),
            **{f"days_ge_36_grid_{y}": float(y_sub.loc[y_sub["year"] == y, "days_ge_36_grid_mean"].iloc[0]) for y in years},
            "days_ge_37_grid_mean_per_yr": round(float(d37_tot.mean() / n_years), 2),
            "days_ge_38_grid_5yr_max_total": int(d38_tot.max()),
            "days_ge_35_dist_daily_mean_per_yr": round(float(np.sum(ddm_all >= 35.0) / n_years), 2),
            "days_ge_36_dist_daily_mean_per_yr": round(float(np.sum(ddm_all >= 36.0) / n_years), 2),
            "diff_2024_minus_5yr_ge_36": round(float(y_sub.loc[y_sub["year"] == years[-1], "days_ge_36_grid_mean"].iloc[0] - d36_tot.mean() / n_years), 2),
        }
        summary_rows.append(rec)

    df_5yr = pd.DataFrame(summary_rows)
    df_5yr["rank_ge_36_5yr"] = df_5yr["days_ge_36_grid_mean_per_yr"].rank(ascending=False, method="min").astype(int)
    df_5yr["rank_ge_36_2024"] = df_5yr[f"days_ge_36_grid_{years[-1]}"].rank(ascending=False, method="min").astype(int)
    df_5yr["rank_shift_5yr_vs_2024"] = df_5yr["rank_ge_36_2024"] - df_5yr["rank_ge_36_5yr"]

    out_dir_interim = Path("data-pipeline/interim")
    out_dir_public = Path("public/data")
    out_dir_interim.mkdir(parents=True, exist_ok=True)
    out_dir_public.mkdir(parents=True, exist_ok=True)

    df_5yr.to_csv(out_dir_interim / "ntpc_29_heat_2020_2024.csv", index=False, encoding="utf-8", lineterminator="\n")
    by_year_df.to_csv(out_dir_interim / "ntpc_29_heat_2020_2024_by_year.csv", index=False, encoding="utf-8", lineterminator="\n")

    districts_json = [{**r, "by_year": by_year_map[r["TOWNCODE"]]} for r in df_5yr.to_dict(orient="records")]
    payload = {
        "meta": {
            "project": "碳開來看｜Open the Carbon Fee（新北示範版）",
            "title": "新北市 29 行政區 2020 至 2024 年（5 年）日最高溫網格彙整",
            "recommended_h1_field": "days_ge_36_grid_mean_per_yr",
            "source_files": [f"觀測_日資料_新北市_最高溫_{y}.csv" for y in years] + [args.shp.name],
            "file_audit_by_year": file_audit,
            "source_agency_in_files": None,
            "license_in_files": None,
            "ntpc_summary_by_year": ntpc_annual_summary,
        },
        "districts": districts_json,
    }
    (out_dir_public / "ntpc_29_heat_2020_2024.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"完成：{len(df_5yr)} 區，Spearman (2024 vs 5yr ≥36°C) = {spearmanr(df_5yr['days_ge_36_grid_mean_per_yr'], df_5yr[f'days_ge_36_grid_{years[-1]}']).statistic:.4f}")


if __name__ == "__main__":
    main()
