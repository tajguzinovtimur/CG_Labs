# Лабораторная №4 — Shadow mapping, вариант 22

Базовое задание (3–4). Основа — лабораторная №3: два текстурированных додекаэдра, динамический UBO, VRAM и staging buffer. Добавлен клетчатый пол.

## Сборка в WSL
Из корня `vulkan-starter-app`:

```bash
sudo apt install libpng-dev
cmake --preset debug -DVulkan_INCLUDE_DIR="/mnt/c/Users/ko5ya/Desktop/STUDY/CG_lab_1/Vulkan-Headers/include"
cmake --build build-debug --parallel 4
./build-debug/vulkan-starter-app
```

Путь к заголовкам — пример из предыдущей лабораторной. Если его нет, найдите `vulkan_core.h` через `find /mnt/c/Users/ko5ya/Desktop/STUDY -name vulkan_core.h`. Нужны заголовки Vulkan 1.4.321 или совместимые более новые для vk-bootstrap, а для запуска — устройство с Vulkan 1.3 и dynamicRendering. Также нужны установленные ранее CMake, Ninja, компилятор C++, glslc, Vulkan loader, зависимости GLFW. При первой сборке CMake скачивает зависимости. Запускать из корня проекта (относительные пути к текстуре и шейдерам).

## Что показать
- В Directional light меняйте Ray direction: направление тени изменяется.
- В Shadow mapping меняйте Orthographic half extent: размер области карты (полная ширина и высота — удвоенное значение).
- Depth bias и Slope bias управляют смещением глубины при растеризации карты.
- Camera и Model сохраняют управление из предыдущей работы.

## Где код
- `source/application.cpp`: `makeShadowImage` создаёт изображение глубины 2048×2048 и сравнивающий сэмплер LESS; `lookAt`, `orthographic`, `lightMatrix` — матрицы света; `makePipeline(true)` — отдельный конвейер без фрагментного шейдера; `shadowBarrier` — переходы layout; `render` — два прохода, сначала `vkCmdBeginRendering`, затем основной render pass.
- `shaders/shadow.vert`: проекция геометрии в пространство света.
- `shaders/dodeca.frag`: `sampler2DShadow` сравнивает глубину; коэффициент видимости умножает прямое освещение, ambient сохраняется.
- `source/graphics_internal.cpp`: запрос Vulkan 1.3 и включение dynamicRendering.

Проверены отдельно CPU-геометрия и матрица проекции света. Полная компиляция и графический запуск не проверены в среде подготовки архива (нет заголовков Vulkan и glslc).
