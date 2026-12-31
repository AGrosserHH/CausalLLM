"""
Download the real-data benchmarks used by evaluate.py (training itself needs no data).

  IHDP  (effect estimation; Hill 2011; 10 replications as distributed with CEVAE)
        747 children, 25 covariates, binary treatment, simulated outcomes with known true effects
  Sachs (causal discovery; Sachs et al. 2005; observational CD3/CD28 data, 853 cells x 11 proteins)
        reference graph: 17-edge consensus network (hard-coded in evaluate.py)

  python download_benchmarks.py
"""
import gzip
import os
import shutil
import urllib.request

IHDP_URL = "https://raw.githubusercontent.com/AMLab-Amsterdam/CEVAE/master/datasets/IHDP/csv/ihdp_npci_{}.csv"
SACHS_URL = "https://www.bnlearn.com/book-crc/code/sachs.data.txt.gz"


def fetch(url, path):
    if os.path.exists(path):
        print("exists:", path)
        return True
    try:
        print("downloading", url)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  FAILED ({e}). Download it manually and save it as {path}")
        return False


def main():
    os.makedirs("data/ihdp", exist_ok=True)
    os.makedirs("data/sachs", exist_ok=True)
    for i in range(1, 11):
        fetch(IHDP_URL.format(i), f"data/ihdp/ihdp_npci_{i}.csv")
    gz = "data/sachs/sachs.data.txt.gz"
    if fetch(SACHS_URL, gz) and not os.path.exists("data/sachs/sachs.data.txt"):
        with gzip.open(gz, "rb") as fi, open("data/sachs/sachs.data.txt", "wb") as fo:
            shutil.copyfileobj(fi, fo)
    print("Done. Alternative Sachs source if the link fails: pip install cdt; "
          "cdt.data.load_dataset('sachs') and save the first 853 rows as whitespace-separated text with a header.")


if __name__ == "__main__":
    main()
