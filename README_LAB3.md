# Лабораторная №3 — вариант 22, базовое задание (оценка 3)

Два экземпляра додекаэдра из лабораторной №2. Одна общая текстура кирпича, UV на каждой грани, освещение Блинна–Фонга, камера и ImGui. Без дополнительных эффектов и push-констант.

## Запуск в WSL

Распакуйте архив отдельно от предыдущих лабораторных. Откройте терминал в папке `vulkan-starter-app` (там, где CMakeLists.txt).

```bash
sudo apt install libpng-dev
cmake --preset debug
cmake --build build-debug --parallel 4
./build-debug/vulkan-starter-app
```

Если для предыдущей работы использовались отдельно скачанные Vulkan-Headers, вместо обычного `cmake --preset debug` укажите тот же путь, например:

```bash
cmake --preset debug -DVulkan_INCLUDE_DIR="/mnt/c/Users/ko5ya/Desktop/STUDY/CG_lab_1/Vulkan-Headers/include"
```

Остальные зависимости и версии оставлены из второй работы. CMake скачивает GLFW, VMA, vk-bootstrap и ImGui при первой настройке. Требуется glslc. Запускайте именно из корня проекта, чтобы программа нашла shaders и textures. На Windows для нативной сборки также требуется libpng, доступная CMake.

## Что показать

Два додекаэдра используют одну текстуру `textures/brick.png`. Изменяйте направление света, ambient, положение камеры, FOV и вращение моделей в ImGui. Текстура заменяет однотонный albedo. Файл PNG создан специально для этой работы; его можно заменить другим PNG под тем же именем.

## Что нового в коде

- `generateDodecahedron`: позиция, нормаль и UV (плоская развертка каждого пятиугольника).
- `loadTexture`: libpng декодирует PNG в RGBA8; VkImage, VkImageView, VkSampler; staging buffer и переходы layout.
- `uploadGeometry`: вершинный и индексный буферы в DEVICE_LOCAL памяти, копирование vkCmdCopyBuffer из staging, барьер перед чтением.
- `initialize`: один descriptor set, binding 0 — динамический UBO, binding 1 — combined image sampler. Размер шага UBO выравнивается по minUniformBufferOffsetAlignment.
- `render`: два вызова vkCmdDrawIndexed, один descriptor set с разными динамическими смещениями. Один UBO хранит две структуры.
- `dodeca.vert`: передает UV во фрагментный шейдер, GPU интерполирует их.
- `dodeca.frag`: texture(albedoTexture, uv) возвращает цвет, который используется в ambient и diffuse; specular остается обычным параметром материала.

## Проверка

Отдельные C++ тесты геометрии и UV (60 записей вершин, 108 индексов, единичные нормали) и декодирования PNG (256×256 RGBA8) прошли. Полная Vulkan-сборка и запуск не проверены: в среде отсутствуют заголовки Vulkan и glslc.
