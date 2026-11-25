# SLIC OpenCL — gslicr

Projekt zawiera jedną implementację SLIC inspirowaną gSLICr: referencyjną ścieżkę CPU oraz ścieżkę GPU w OpenCL C 1.2. Historyczny wariant `original` został usunięty. OpenCV wczytuje obrazy, konwertuje BGR do CIELAB i zapisuje wizualizacje.

## Struktura

| Plik | Rola |
| --- | --- |
| `src/main.cpp` | CLI, uruchamianie CPU/GPU, walidacja, profil i zapis wyników. |
| `src/gslicr_common.h/.cpp` | Wspólne typy, geometria siatki i kafelków, inicjalizacja centrów, connectivity oraz rysowanie granic. |
| `src/gslicr_cpu.h/.cpp` | Referencyjna implementacja CPU i diagnostyka iteracji. |
| `src/gslicr_opencl.h/.cpp` | Zasoby OpenCL, uruchamianie kerneli, readback i profilowanie. |
| `src/gpu_manager.h/.cpp` | Wykrywanie GPU OpenCL, wybór urządzenia i wczytywanie źródła kerneli. |
| `kernels/gslicr_kernels.cl` | Jądra OpenCL C 1.2: assignment, akumulacja, redukcja i update centrów. |
| `CMakeLists.txt` | Konfiguracja C++17, OpenCL i OpenCV. |

## Algorytm

Centra są rozmieszczane na regularnej siatce i indeksowane wierszami. Identyfikatory pozostają stałe w iteracjach. Piksel sprawdza centra w sąsiedztwie 3×3 swojej komórki. Odległość łączy kwadrat różnicy Lab z kwadratem odległości przestrzennej pomnożonym przez `(compactness / nominal_step)^2`. Po przypisaniu pikseli sumowane są pięć wartości `[sumL, sumA, sumB, sumX, sumY]` i licznik. Redukcja nie używa globalnych atomików; pusty klaster zachowuje poprzednie centrum. Po ostatniej iteracji wspólna funkcja connectivity naprawia etykiety nieciągłe.

### Warianty akumulacji GPU

- `reference` (domyślny): jeden work-group na kafelek; sloty centrów skanują wczytane do pamięci lokalnej piksele.
- `parallel` (eksperymentalny): work-group na parę kafelek/slot centrum; work-itemy równolegle sprawdzają piksele i redukują wkłady w pamięci lokalnej. Zapisuje do tego samego bufora częściowego i korzysta ze wspólnego `final_reduce`.

Wariant równoległy zwiększa liczbę work-groupów i może wielokrotnie odczytywać dane kafelka. Wydajność zależy od urządzenia i wymaga pomiaru. Oba warianty wykorzystują OpenCL 1.2 bez rozszerzeń producentów; `reference` pozostaje domyślny.

## Struktura danych i odpowiedzialności

- Centrum jest zapisane jako pięć floatów `[L,a,b,x,y]`; jego row-major ID nie zmienia się po aktualizacji średniej.
- Mapa etykiet zawiera jedno ID centrum na piksel.
- `gslicr_common` zawiera wspólną geometrię, inicjalizację, connectivity i wizualizację.
- `gslicr_cpu` jest ścieżką referencyjną CPU.
- `gslicr_opencl` zarządza iteracjami GPU i eventami profilującymi.
- `gpu_manager` enumeruje platformy bez zależności od vendora i wybiera wyłącznie urządzenia GPU.

## CLI

```powershell
SLIC_OpenCL.exe <obraz> [liczba_centrów] [compactness] [iteracje] [--algorithm gslicr]
  [--mode cpu|gpu|both] [--device gpu|gpu:N]
  [--accumulation reference|parallel] [--validate] [--no-display]
SLIC_OpenCL.exe --list-devices
```

`--algorithm gslicr` jest opcjonalne dla zgodności ze starszymi poleceniami; inne algorytmy nie są dostępne.

Przykłady PowerShell z katalogu projektu:

```powershell
cmake -S . -B build
cmake --build build --config Release
.\build\Release\SLIC_OpenCL.exe images/rick_512x512.png 1000 10 10 --mode both --validate
.\build\Release\SLIC_OpenCL.exe images/test_image.tif 1000 10 10 --mode gpu --accumulation reference
.\build\Release\SLIC_OpenCL.exe images/test_image.tif 1000 10 10 --mode gpu --accumulation parallel
```

Tryb `both` porównuje CPU i GPU bezpośrednio, po dopasowaniu bijektywnym oraz zachowaną metodą wiele-do-jednego. Flaga `--validate` odczytuje etykiety i liczniki GPU po każdej iteracji, sprawdza histogram oraz raportuje puste klastry, błędne ID i piksele bez przypisania. Normalny tryb nie wykonuje tych dodatkowych odczytów.

Wyniki trafiają do `results/gslicr_cpu_boundaries.png` i `results/gslicr_gpu_boundaries.png`. Granice CPU mają jeden piksel szerokości; GPU zachowuje dotychczasowy styl wizualizacji.

## Profilowanie

Czasy kerneli są sumami zdarzeń OpenCL z `CL_PROFILING_COMMAND_START/END`; średnia to suma podzielona przez liczbę iteracji. Raport obejmuje wybrany kernel akumulacji, `final_reduce`, sumę eventów, transfery, connectivity i czas pipeline. Czas przygotowania/zapisu rekordów wariantu równoległego jest częścią eventu tego kernela i jest pokazany jako pomiar wliczony, a nie dodawany ponownie.

## Weryfikacja

Porównaj oba warianty na tym samym obrazie, urządzeniu i parametrach. Najpierw sprawdź `--validate`: suma liczników powinna odpowiadać liczbie pikseli, a histogram etykiet licznikom klastrów. Następnie wykonaj powtarzane pomiary bez walidacji, ponieważ odczyty diagnostyczne wpływają na pipeline. Poprawność i wydajność na AMD, NVIDIA i Intel wymagają samodzielnego potwierdzenia; nie są tu deklarowane jako zweryfikowane.
