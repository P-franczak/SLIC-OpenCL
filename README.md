# SLIC OpenCL

Segmentacja obrazu na superpiksele algorytmem **SLIC** (Simple Linear Iterative Clustering) z implementacją na **CPU** (C++17) i **GPU** (OpenCL C 1.2). Projekt zawiera dwa warianty algorytmu: klasyczny **SLIC original** oraz **gSLICr**, oraz aplikację graficzną do uruchamiania, podglądu i porównywania wyników.

<img width="1447" height="963" alt="945712461_1781970109555438_5159320788225407647_n" src="https://github.com/user-attachments/assets/187780cc-461d-4ee7-ac35-e3a56e506b06" />


## Możliwości

- dwa algorytmy: **SLIC original** i **gSLICr**,
- obliczenia na **CPU** lub **GPU** (dowolne GPU z OpenCL 1.2, bez rozszerzeń producentów),
- parametry: liczba superpikseli, `compactness`, liczba iteracji,
- podgląd wyniku **iteracja po iteracji**,
- zakładka **porównania CPU i GPU** dla tego samego obrazu i parametrów,
- pomiar czasów etapów (zdarzenia profilujące OpenCL).

## Wymagania

| Składnik | Wersja |
| --- | --- |
| Kompilator C++ | C++17 (np. MSVC 2019+, GCC 9+) |
| CMake | ≥ 3.20 |
| OpenCV | 4.x |
| OpenCL | SDK / ICD loader + sterownik GPU z obsługą OpenCL 1.2 |

## Szybki start

```powershell
cmake -S . -B build
cmake --build build --config Release
```
## Struktura repozytorium

```
src/        kod C++ (algorytmy CPU, host OpenCL, wybór GPU, aplikacja)
kernels/    jądra OpenCL C 1.2
images/     obrazy testowe
results/    przykładowe wyniki
```

## Dokumentacja

Pełna dokumentacja znajduje się w [wiki projektu](../../wiki):

- [Algorytm SLIC](../../wiki/Algorytm-SLIC): SLIC original i gSLICr
- [Implementacja GPU](../../wiki/Implementacja-GPU): kernele, bufory, kafelkowanie
- [Weryfikacja](../../wiki/Weryfikacja): porównanie CPU i GPU
- [Wydajność](../../wiki/Wydajność): metodologia i wyniki pomiarów

  ## Bibliografia

- R. Achanta i in., *SLIC Superpixels Compared to State-of-the-Art Superpixel Methods*, IEEE TPAMI, 2012.
- C. Y. Ren, V. A. Prisacariu, I. D. Reid, *gSLICr: SLIC superpixels at over 250Hz*, arXiv:1509.04232, 2015.

