# Prerrequisitos del laboratorio

Estos pasos los completa el facilitador **antes** de que el participante abra el taller. Durante la sesión no se instala software. El participante solo abre Visual Studio Code, elige el kernel y ejecuta el notebook de [README.md](README.md).

Haz toda la preparación con el mismo usuario de Windows que va a usar el participante. Si creas el entorno como administrador y luego abren Visual Studio Code con otro usuario, el kernel y la carpeta no coinciden.

## Qué debe quedar listo


| Requisito     | Estado esperado                                                                  |
| ------------- | -------------------------------------------------------------------------------- |
| Equipo        | Windows Server 2019 o 2022, 64 bits, con experiencia de escritorio               |
| CPU y memoria | 4 núcleos, 8 GB de RAM (recomendado 16 GB) y 10 GB libres en el disco del perfil |
| Editor        | Visual Studio Code con las extensiones Python y Jupyter                          |
| Carpeta       | `C:\Users\<usuario>\nlp_banking_lab`                                             |
| Entorno       | `nlp_banking_lab\nlp_env`                                                        |
| Kernel        | Entorno `nlp_env` con Python 3.11.9, registrado también como **Python (nlp_banking_lab)** |
| Python        | 3.11.9, 64 bits                                                                  |
| Librerías     | Las versiones de la sección 6                                                    |


Usa exactamente Python 3.11.9 de 64 bits. Windows Server Core, Python de 32 bits y otras versiones de Python (por ejemplo 3.10 o 3.12) no sirven para este laboratorio: el taller se probó con 3.11.9 y TensorFlow 2.15 no funciona con Python 3.12. TensorFlow 2.15 se usa en CPU: no hace falta GPU.

## 1. Habilitar rutas largas

TensorFlow anida archivos por debajo de los 260 caracteres. En PowerShell **ejecutado como administrador**:

```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
```

Cierra la sesión y vuelve a entrar antes de instalar las librerías. Si una política de dominio bloquea la clave, habilita *Enable Win32 long paths* en la directiva del equipo.

## 2. Instalar el runtime de Visual C++ y WebView2

1. Instala [Microsoft Visual C++ Redistributable 2015-2022 x64](https://aka.ms/vs/17/release/vc_redist.x64.exe). TensorFlow lo necesita para cargar sus DLL.
2. Instala [WebView2 Runtime Evergreen x64](https://developer.microsoft.com/microsoft-edge/webview2/) si Visual Studio Code no abre la ventana en el servidor.



## 3. Instalar Python 3.11.9 de 64 bits

1. Descarga el **Windows installer (64-bit)** de [Python 3.11.9](https://www.python.org/downloads/release/python-3119/). El archivo se llama `python-3.11.9-amd64.exe`.
2. Ejecútalo y marca **Add python.exe to PATH**.
3. Marca **Install launcher for all users (py)**.
4. Pulsa **Install Now** y espera a que termine.

Cierra PowerShell, ábrelo de nuevo y comprueba:

```powershell
py -3.11 --version
py -3.11 -c "import struct, sys; bits = struct.calcsize('P') * 8; print(bits); assert bits == 64; assert sys.version_info[:3] == (3, 11, 9)"
```

El primer comando debe mostrar exactamente `Python 3.11.9` y el segundo debe imprimir `64`. Si aparece otra versión 3.11 (por ejemplo `Python 3.11.4`), desinstálala desde **Configuración > Aplicaciones** y vuelve a instalar la 3.11.9.

## 4. Instalar Visual Studio Code y las extensiones

1. Instala [Visual Studio Code para Windows x64](https://code.visualstudio.com/download) con el **System Installer**. Marca **Add to PATH**.
2. Abre un PowerShell nuevo:

```powershell
code --install-extension ms-python.python
code --install-extension ms-toolsai.jupyter
```

Si `code` no se reconoce, abre Visual Studio Code, pulsa `Ctrl+Shift+P` y ejecuta **Shell Command: Install 'code' command in PATH**. Después abre otra terminal.

## 5. Crear la carpeta del laboratorio

En PowerShell, con el usuario del participante:

```powershell
$Base = Join-Path $env:USERPROFILE "nlp_banking_lab"
$dirs = @(
  "data\raw",
  "data\processed",
  "models",
  "notebooks",
  "embeddings",
  "nltk_data"
)
foreach ($dir in $dirs) {
  New-Item -ItemType Directory -Force -Path (Join-Path $Base $dir) | Out-Null
}
Set-Location $Base
```



## 6. Crear el entorno e instalar las librerías

> **Importante: usa una conexión por cable.** En este paso se descargan TensorFlow y las demás librerías, en total varios cientos de MB (ya instaladas ocupan cerca de 2 GB). Por wifi (inalámbrica) la descarga puede tardar mucho o cortarse. Conecta el equipo a la red con cable de red (Ethernet) antes de empezar. Si solo hay wifi, acércate al módem y no cierres la ventana de PowerShell mientras descarga.

Sigue en la misma carpeta. El archivo de requisitos se escribe sin BOM: en PowerShell 5.1 un BOM hace que pip no reconozca la primera librería.

No instales el paquete `keras` suelto. Keras entra con TensorFlow 2.15. Gast 0.5.4 y SciPy 1.12.0 van fijos porque las versiones más nuevas que pip elegiría rompen TensorFlow o Gensim.

```powershell
$Base = Join-Path $env:USERPROFILE "nlp_banking_lab"
Set-Location $Base

$utf8NoBom = New-Object System.Text.UTF8Encoding $false
$requirements = @(
  "tensorflow==2.15.0",
  "gast==0.5.4",
  "numpy==1.26.4",
  "pandas==2.2.1",
  "scikit-learn==1.4.1.post1",
  "nltk==3.8.1",
  "gensim==4.3.2",
  "scipy==1.12.0",
  "matplotlib==3.8.3",
  "Unidecode==1.3.8",
  "ipykernel==6.29.4"
)
[System.IO.File]::WriteAllLines((Join-Path $Base "requirements.txt"), $requirements, $utf8NoBom)

py -3.11 -m venv nlp_env
& .\nlp_env\Scripts\python.exe -m pip install --upgrade "pip==24.0" --disable-pip-version-check
& .\nlp_env\Scripts\python.exe -m pip install -r requirements.txt --disable-pip-version-check
& .\nlp_env\Scripts\python.exe -m ipykernel install --user --name nlp_banking_lab --display-name "Python (nlp_banking_lab)"
```

La instalación de TensorFlow puede tardar varios minutos. El comando usa `nlp_env\Scripts\python.exe`, así que no depende de activar el entorno. La opción `--disable-pip-version-check` evita que pip revise si hay versiones más nuevas, para que no aparezcan avisos de actualización; no cambia lo que se instala.

> **Aviso sobre lo que verás en pantalla:**
>
> - Al final aparece una línea larga que empieza con `Successfully installed`. Además de las librerías de la lista, menciona otros paquetes que ellas necesitan (por ejemplo `keras`, `protobuf` o `grpcio`), cada uno con su propio número de versión. Es normal. Lo importante es que en esa lista aparezcan `tensorflow-2.15.0`, `numpy-1.26.4`, `pandas-2.2.1`, `scikit-learn-1.4.1.post1`, `nltk-3.8.1`, `gensim-4.3.2`, `scipy-1.12.0`, `matplotlib-3.8.3`, `Unidecode-1.3.8` e `ipykernel-6.29.4`.
> - **No actualices pip ni las librerías.** Si en algún momento ves un mensaje que sugiere una versión más reciente, ignóralo. El taller se probó con las versiones que instalan estos comandos (pip 24.0 y las librerías de la lista); usa esas.

## 7. Dejar lista la lista de palabras vacías

Así el participante no necesita internet durante el taller. En la misma carpeta:

```powershell
& .\nlp_env\Scripts\python.exe -c "import nltk, os; destino = os.path.join(os.getcwd(), 'nltk_data'); nltk.download('stopwords', download_dir=destino)"
```



## 8. Checklist final

Usa esta lista para confirmar que el entorno quedó bien preparado. Sigue los puntos en orden y marca cada casilla cuando hayas hecho lo que indica y veas el resultado esperado. Si un resultado no coincide, vuelve al paso señalado entre paréntesis. Las casillas se marcan con un clic en la página del taller; las marcas se guardan solo en tu navegador y siguen ahí si vuelves a abrir la página.

### Python y librerías

Cierra PowerShell, ábrelo de nuevo con el usuario del participante (sin "Ejecutar como administrador") y entra a la carpeta del laboratorio:

```powershell
Set-Location (Join-Path $env:USERPROFILE "nlp_banking_lab")
```

Después ejecuta cada comando por separado.

- [ ] Ejecuta `py -3.11 --version`. Debe mostrar exactamente `Python 3.11.9` (paso 3).
- [ ] Ejecuta `& .\nlp_env\Scripts\python.exe --version`. Debe mostrar `Python 3.11.9`, lo que confirma que el entorno se creó con esa versión (paso 6).
- [ ] Ejecuta `& .\nlp_env\Scripts\python.exe -m pip --version`. Debe mostrar `pip 24.0` y una ruta que contiene `nlp_env` (paso 6).
- [ ] Ejecuta este comando. Debe mostrar la ruta `...\nlp_banking_lab\nlp_env\Scripts\python.exe` y estas versiones: TensorFlow 2.15.0, NumPy 1.26.4, pandas 2.2.1, scikit-learn 1.4.1.post1, NLTK 3.8.1, Gensim 4.3.2, SciPy 1.12.0 y Matplotlib 3.8.3 (paso 6). Antes pueden salir avisos de TensorFlow en texto rojo o amarillo; no impiden usar el entorno.

  ```powershell
  & .\nlp_env\Scripts\python.exe -c "import sys, tensorflow as tf, numpy, pandas, sklearn, nltk, gensim, scipy, matplotlib, unidecode; print(sys.executable); print('TensorFlow', tf.__version__); print('NumPy', numpy.__version__); print('pandas', pandas.__version__); print('scikit-learn', sklearn.__version__); print('NLTK', nltk.__version__); print('Gensim', gensim.__version__); print('SciPy', scipy.__version__); print('Matplotlib', matplotlib.__version__)"
  ```

- [ ] Ejecuta `& .\nlp_env\Scripts\jupyter.exe kernelspec list`. Debe aparecer el kernel `nlp_banking_lab` (paso 6).
- [ ] Ejecuta `Test-Path .\nltk_data\corpora\stopwords\spanish`. Debe mostrar `True`: la lista de palabras vacías ya está descargada (paso 7).
- [ ] Ejecuta `Get-ItemPropertyValue "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled`. Debe mostrar `1` (paso 1).

### Visual Studio Code

- [ ] En PowerShell, ejecuta `code --version`. Debe mostrar un número de versión (paso 4).
- [ ] En PowerShell, ejecuta `code --list-extensions`. La lista debe incluir `ms-python.python` y `ms-toolsai.jupyter` (paso 4).
- [ ] Abre Visual Studio Code con el usuario del participante, sin "Ejecutar como administrador". Selecciona **Archivo > Abrir carpeta**, elige `C:\Users\<usuario>\nlp_banking_lab` y confía en la carpeta si lo pregunta. En el explorador de la izquierda deben verse `data`, `embeddings`, `models`, `nlp_env`, `nltk_data` y `notebooks` (pasos 5 y 6).

### Notebook de prueba

Este notebook solo sirve para comprobar que Visual Studio Code ejecuta código con el entorno del laboratorio. Al final se borra.

- [ ] Crea el notebook: selecciona **Archivo > Nuevo archivo** y elige **Jupyter Notebook**. Guárdalo con **Archivo > Guardar como**, dentro de la carpeta `notebooks`, con el nombre `prueba.ipynb` (paso 4).
- [ ] Elige el kernel: en la parte superior derecha del notebook haz clic en **Seleccionar kernel**, selecciona **Entornos de Python** y después `nlp_env`. Debe aparecer con la versión `3.11.9` y una ruta que termina en `nlp_env\Scripts\python.exe` (pasos 3 y 6).

  Si `nlp_env` no aparece, cierra Visual Studio Code, vuelve a abrir la carpeta y repite este punto. Como alternativa, después de **Seleccionar kernel** puedes elegir **Kernel de Jupyter existente** (Existing Jupyter Kernel) y luego **Python (nlp_banking_lab)**, el kernel registrado en el paso 6.

- [ ] Pulsa **+ Código**, pega este código y ejecuta la celda con el triángulo que está a su izquierda. Debajo debe aparecer un texto que empieza con `3.11.9`, por ejemplo `3.11.9 (tags/v3.11.9:...) [MSC v.1938 64 bit (AMD64)]` (pasos 3 y 6).

  ```python
  import sys
  print(sys.version)
  ```

- [ ] Pulsa otra vez **+ Código**, pega este código y ejecuta la celda. Debajo debe aparecer `2.15.0`. Antes pueden salir avisos de TensorFlow; no son errores (paso 6).

  ```python
  import tensorflow as tf
  print(tf.__version__)
  ```

### Equipo

- [ ] Borra el archivo `prueba.ipynb`: cierra el notebook y, en el explorador de Visual Studio Code, haz clic derecho sobre `notebooks\prueba.ipynb` y elige **Eliminar**. El participante crea `notebooks\siamese_banking_duplicates.ipynb` al empezar el taller.
- [ ] Confirma que hiciste toda la preparación con el mismo usuario de Windows que usará el participante.

Cuando todas las casillas estén marcadas, el entorno está listo para el taller.

## Si algo falla


| Síntoma                                                                       | Qué hacer                                                                                                                                                        |
| ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `py` no se reconoce                                                           | Vuelve a instalar Python con el py launcher y abre una terminal nueva                                                                                            |
| `python` abre Microsoft Store                                                 | Usa `py -3.11` o `.\nlp_env\Scripts\python.exe`                                                                                                                  |
| La activación del entorno dice que la ejecución de scripts está deshabilitada | No actives el entorno. Usa `nlp_env\Scripts\python.exe`                                                                                                          |
| `DLL load failed while importing _pywrap_tensorflow_internal`                 | Instala el redistribuible de Visual C++ x64 y reinicia la sesión                                                                                                 |
| `FileNotFoundError` al instalar TensorFlow                                    | Confirma que `LongPathsEnabled` quedó en 1 y que cerraste la sesión                                                                                              |
| pip no llega a PyPI por un proxy                                              | Agrega `--proxy http://host:puerto` al comando `pip install`                                                                                                     |
| El certificado TLS del proxy intercepta pip                                   | Agrega `--trusted-host pypi.org --trusted-host files.pythonhosted.org`                                                                                           |
| Visual Studio Code abre en blanco                                             | Instala WebView2 Runtime x64                                                                                                                                     |
| El kernel no aparece                                                          | Repite `python.exe -m ipykernel install --user --name nlp_banking_lab --display-name "Python (nlp_banking_lab)"` con el Python de `nlp_env` y recarga la ventana |


