"""Export the notebook's three blanked FE fields and streamwise-velocity previews."""
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 1. 读取 Tecplot 结构网格 POINT dat

def read_tecplot_point_dat(filepath):
    """
    读取类似：
        TITLE = ...
        VARIABLES = "X", "Y", "rho", "u", "v", "vor"
        ZONE T="...", I=256, J=128, F=POINT
    的结构网格 Tecplot dat 文件。
    """
    filepath = Path(filepath)

    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    var_names = None
    nx = None
    ny = None
    data_start = None

    for i, line in enumerate(lines):
        s = line.strip()

        if s.upper().startswith("VARIABLES"):
            rhs = s.split("=", 1)[1]
            var_names = [p.strip().strip('"') for p in rhs.split(",")]

        if s.upper().startswith("ZONE"):
            items = s.replace(",", " ").split()
            for item in items:
                if item.startswith("I="):
                    nx = int(item.split("=")[1])
                elif item.startswith("J="):
                    ny = int(item.split("=")[1])
            data_start = i + 1
            break

    if var_names is None:
        raise ValueError(f"未找到 VARIABLES: {filepath}")
    if nx is None or ny is None:
        raise ValueError(f"未找到 I/J: {filepath}")
    if data_start is None:
        raise ValueError(f"未找到数据区起点: {filepath}")

    arr = np.loadtxt(lines[data_start:], dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]

    if arr.shape[0] != nx * ny:
        raise ValueError(f"{filepath} 数据点数不匹配，读到 {arr.shape[0]} 行，但 I*J={nx*ny}")

    if arr.shape[1] != len(var_names):
        raise ValueError(f"{filepath} 列数不匹配，数据列={arr.shape[1]}，变量数={len(var_names)}")

    data_dict = {}
    for k, name in enumerate(var_names):
        data_dict[name] = arr[:, k].reshape(ny, nx)

    meta = {
        "nx": nx,
        "ny": ny,
        "var_names": var_names,
        "filepath": str(filepath),
    }
    return data_dict, meta

# 2. 手动矩形障碍 mask

def build_rect_mask_from_xy(data_dict, x_min, x_max, y_min, y_max):
    X = data_dict["X"]
    Y = data_dict["Y"]
    return (X >= x_min) & (X <= x_max) & (Y >= y_min) & (Y <= y_max)

# 3. 自动识别障碍物（可选）

def detect_obstacle_mask_auto(data_dict, speed_tol=1e-12):
    u = data_dict.get("u", None)
    v = data_dict.get("v", None)
    if u is None or v is None:
        raise ValueError("自动识别需要变量 u 和 v。")

    speed = np.sqrt(u**2 + v**2)
    mask = speed <= speed_tol

    ny, nx = mask.shape
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False

    if not np.any(mask):
        smax = np.nanmax(speed)
        mask = speed <= max(1e-10, 1e-6 * smax)
        mask[0, :] = False
        mask[-1, :] = False
        mask[:, 0] = False
        mask[:, -1] = False

    if not np.any(mask):
        raise ValueError("自动识别失败，没有找到障碍物区域。")

    return mask

# 4. 结构网格 -> FEQUADRILATERAL，并挖掉障碍物区域

def structured_to_fequad_without_obstacle(data_dict, obstacle_mask):
    """
    输入：
        data_dict: 结构网格二维场
        obstacle_mask: 节点级 mask，True 表示障碍物内部节点

    输出：
        node_vars_1d: dict，每个变量对应保留下来的节点数据（1D）
        conn: (nelem, 4) 的单元连接表，1-based，Tecplot FEQUADRILATERAL
    """
    ny, nx = obstacle_mask.shape

    # 先决定哪些单元保留：
    # 只要 4 个角点里有任意点在障碍物里，这个单元就删掉

    keep_cell = np.ones((ny - 1, nx - 1), dtype=bool)
    for j in range(ny - 1):
        for i in range(nx - 1):
            corners = [
                obstacle_mask[j, i],
                obstacle_mask[j, i + 1],
                obstacle_mask[j + 1, i + 1],
                obstacle_mask[j + 1, i],
            ]
            if any(corners):
                keep_cell[j, i] = False

    # 再找出所有被保留单元实际用到的节点

    used_nodes = np.zeros((ny, nx), dtype=bool)
    for j in range(ny - 1):
        for i in range(nx - 1):
            if keep_cell[j, i]:
                used_nodes[j, i] = True
                used_nodes[j, i + 1] = True
                used_nodes[j + 1, i + 1] = True
                used_nodes[j + 1, i] = True

    # 老节点编号 -> 新节点编号（Tecplot 从 1 开始）
    node_id_map = -np.ones((ny, nx), dtype=int)
    new_id = 1
    for j in range(ny):
        for i in range(nx):
            if used_nodes[j, i]:
                node_id_map[j, i] = new_id
                new_id += 1

    # 节点变量导出为 1D

    node_vars_1d = {k: [] for k in data_dict.keys()}
    for j in range(ny):
        for i in range(nx):
            if used_nodes[j, i]:
                for k in data_dict.keys():
                    node_vars_1d[k].append(float(data_dict[k][j, i]))

    for k in node_vars_1d.keys():
        node_vars_1d[k] = np.array(node_vars_1d[k], dtype=float)

    # 单元连接表
    # Tecplot FEQUADRILATERAL: 4 nodes per element

    conn = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            if keep_cell[j, i]:
                n1 = node_id_map[j, i]
                n2 = node_id_map[j, i + 1]
                n3 = node_id_map[j + 1, i + 1]
                n4 = node_id_map[j + 1, i]
                conn.append([n1, n2, n3, n4])

    conn = np.array(conn, dtype=int)
    return node_vars_1d, conn, keep_cell, used_nodes

# 5. 导出 FEQUADRILATERAL Tecplot dat

def write_tecplot_fequad_dat(filepath, node_vars_1d, conn, zone_title="BlankedField"):
    """
    Tecplot ASCII FEQUADRILATERAL:
        VARIABLES = ...
        ZONE N=..., E=..., ZONETYPE=FEQUADRILATERAL, DATAPACKING=POINT
        node data ...
        connectivity ...
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    var_names = list(node_vars_1d.keys())
    nnode = len(next(iter(node_vars_1d.values())))
    nelem = conn.shape[0]

    with open(filepath, "w", encoding="utf-8") as f:
        f.write('TITLE = "Blanked obstacle FE export"\n')
        f.write("VARIABLES = " + ", ".join([f'"{v}"' for v in var_names]) + "\n")
        f.write(
            f'ZONE T="{zone_title}", N={nnode}, E={nelem}, '
            f'ZONETYPE=FEQUADRILATERAL, DATAPACKING=POINT\n'
        )

        # 节点数据
        for idx in range(nnode):
            vals = [node_vars_1d[k][idx] for k in var_names]
            f.write(" ".join([f"{float(v):.12e}" for v in vals]) + "\n")

        # 单元连接
        for e in range(nelem):
            n1, n2, n3, n4 = conn[e]
            f.write(f"{n1} {n2} {n3} {n4}\n")

# 6. 简单预览

def preview_fe_result(node_vars_1d, conn, field_name="u", savepath=None):
    """
    简单散点预览，不是 Tecplot 替代，只是快速检查是否挖空成功
    """
    X = node_vars_1d["X"]
    Y = node_vars_1d["Y"]
    F = node_vars_1d[field_name]

    plt.figure(figsize=(6.5, 3.2))
    sc = plt.scatter(X, Y, c=F, s=4, cmap="RdBu_r")
    plt.gca().set_aspect("equal")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"{field_name} (FE blanked preview)")
    plt.colorbar(sc, shrink=0.9)

    if savepath is not None:
        plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close()

# 7. 单文件处理

def process_one_dat_to_fe(
    infile,
    outfile_dat,
    obstacle_mode="manual",
    rect_xy=None,
    speed_tol=1e-12,
    preview_field="u",
    preview_png=None,
):
    data_dict, meta = read_tecplot_point_dat(infile)

    if obstacle_mode == "manual":
        if rect_xy is None:
            raise ValueError("manual 模式必须提供 rect_xy=(x_min, x_max, y_min, y_max)")
        obstacle_mask = build_rect_mask_from_xy(data_dict, *rect_xy)
    elif obstacle_mode == "auto":
        obstacle_mask = detect_obstacle_mask_auto(data_dict, speed_tol=speed_tol)
    else:
        raise ValueError("obstacle_mode 只能是 'manual' 或 'auto'")

    node_vars_1d, conn, keep_cell, used_nodes = structured_to_fequad_without_obstacle(
        data_dict, obstacle_mask
    )

    write_tecplot_fequad_dat(
        outfile_dat,
        node_vars_1d,
        conn,
        zone_title=f"{Path(infile).stem}_blanked_FE"
    )

    preview_fe_result(
        node_vars_1d,
        conn,
        field_name=preview_field,
        savepath=preview_png,
    )

    return node_vars_1d, conn, obstacle_mask

# 8. 批处理

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing the three solver DAT files")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rect", type=float, nargs=4, default=(1.15, 1.55, 0.85, 1.15),
                        metavar=("XMIN","XMAX","YMIN","YMAX"),
                        help="Display mask in the recorded notebook")
    args = parser.parse_args()
    out = args.out or args.results / "blanked_fe_output"
    out.mkdir(parents=True, exist_ok=True)
    for model in ("qsrt", "qmrt", "ns"):
        stem = f"{model}_periodic_square"
        process_one_dat_to_fe(args.results / f"{stem}.dat", out / f"{stem}_blank_fe.dat",
                              obstacle_mode="manual", rect_xy=args.rect, preview_field="u",
                              preview_png=out / f"{stem}_blank_fe_u_preview.png")

if __name__ == "__main__":
    main()
