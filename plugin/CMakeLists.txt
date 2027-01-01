cmake_minimum_required(VERSION 3.22)
project(BeatDeconstructor VERSION 2.0.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
include(FetchContent)
FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG ae9ad0d7bc5f7a96d11c69b23c1560132aadb99a) # 9.0.7
FetchContent_MakeAvailable(JUCE)
# The codes identify the plugin inside saved projects. Never change them.
juce_add_plugin(BeatDeconstructor
    PRODUCT_NAME "Beat Deconstructor" COMPANY_NAME "BG Vocal Lab" DESCRIPTION "Song to stems, MIDI and new sounds" BUNDLE_ID com.bgvocallab.beatdeconstructor
    PLUGIN_MANUFACTURER_CODE BgVL PLUGIN_CODE Bgd1 FORMATS VST3 Standalone VST3_CATEGORIES Instrument Tools
    IS_SYNTH TRUE NEEDS_MIDI_INPUT FALSE NEEDS_MIDI_OUTPUT FALSE EDITOR_WANTS_KEYBOARD_FOCUS TRUE COPY_PLUGIN_AFTER_BUILD FALSE)
target_sources(BeatDeconstructor PRIVATE Source/Player.cpp Source/Processor.cpp Source/Editor.cpp)
target_compile_definitions(BeatDeconstructor PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0 JUCE_STRICT_REFCOUNTEDPOINTER=1)
target_link_libraries(BeatDeconstructor PRIVATE juce::juce_audio_processors juce::juce_audio_formats juce::juce_audio_utils PUBLIC juce::juce_recommended_config_flags)
if(MSVC)
    set_source_files_properties(Source/Player.cpp Source/Processor.cpp Source/Editor.cpp PROPERTIES COMPILE_OPTIONS "/W4;/utf-8;/permissive-")
endif()

option(BEATDECON_TESTS "Build the test program" ON)
if(BEATDECON_TESTS)
    juce_add_console_app(plugin_test PRODUCT_NAME "plugin_test")
    target_sources(plugin_test PRIVATE ../tests/plugin_test.cpp)
    target_include_directories(plugin_test PRIVATE Source $<TARGET_PROPERTY:BeatDeconstructor,INCLUDE_DIRECTORIES>)
    target_compile_definitions(plugin_test PRIVATE $<TARGET_PROPERTY:BeatDeconstructor,COMPILE_DEFINITIONS>)
    target_link_libraries(plugin_test PRIVATE BeatDeconstructor)
endif()
