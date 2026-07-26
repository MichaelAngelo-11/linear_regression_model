import 'dart:async';
import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

void main() {
  runApp(const StudentGradePredictorApp());
}

class StudentGradePredictorApp extends StatelessWidget {
  const StudentGradePredictorApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Student Grade Predictor',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorSchemeSeed: Colors.indigo,
        useMaterial3: true,
      ),
      home: const PredictionPage(),
    );
  }
}

/// -----------------------------------------------------------------------
/// Deployed Render API base URL.
/// -----------------------------------------------------------------------
const String kApiBaseUrl = "https://student-grade-prediction-api-icsr.onrender.com";

/// Type of input widget to render for a given field.
enum FieldKind { dropdown, number }

class FieldSpec {
  final String key;
  final String label;
  final FieldKind kind;
  final List<String> options; // used when kind == dropdown
  final int? min; // used when kind == number
  final int? max; // used when kind == number

  FieldSpec.dropdown(this.key, this.label, this.options)
      : kind = FieldKind.dropdown,
        min = null,
        max = null;

  FieldSpec.number(this.key, this.label, this.min, this.max)
      : kind = FieldKind.number,
        options = const [];
}

class PredictionPage extends StatefulWidget {
  const PredictionPage({super.key});

  @override
  State<PredictionPage> createState() => _PredictionPageState();
}

class _PredictionPageState extends State<PredictionPage> {
  final _formKey = GlobalKey<FormState>();

  // Every field the model needs (matches the FastAPI Pydantic schema).
  // Dropdown fields use the EXACT same allowed values as the API's
  // Pydantic Literal[...] types, so an invalid value can never be
  // submitted. Number fields carry the same min/max as Field(ge=,le=).
  late final List<FieldSpec> _fields = [
    FieldSpec.dropdown("school", "School", ["GP", "MS"]),
    FieldSpec.dropdown("sex", "Sex", ["F", "M"]),
    FieldSpec.number("age", "Age", 15, 22),
    FieldSpec.dropdown("address", "Address Type (Urban/Rural)", ["U", "R"]),
    FieldSpec.dropdown("famsize", "Family Size (<=3 / >3)", ["LE3", "GT3"]),
    FieldSpec.dropdown("Pstatus", "Parents Status (Together/Apart)", ["T", "A"]),
    FieldSpec.number("Medu", "Mother's Education", 0, 4),
    FieldSpec.number("Fedu", "Father's Education", 0, 4),
    FieldSpec.dropdown("Mjob", "Mother's Job",
        ["teacher", "health", "services", "at_home", "other"]),
    FieldSpec.dropdown("Fjob", "Father's Job",
        ["teacher", "health", "services", "at_home", "other"]),
    FieldSpec.dropdown(
        "reason", "Reason for School", ["home", "reputation", "course", "other"]),
    FieldSpec.dropdown("guardian", "Guardian", ["mother", "father", "other"]),
    FieldSpec.number("traveltime", "Travel Time", 1, 4),
    FieldSpec.number("studytime", "Weekly Study Time", 1, 4),
    FieldSpec.number("failures", "Past Failures", 0, 4),
    FieldSpec.dropdown("schoolsup", "Extra School Support", ["yes", "no"]),
    FieldSpec.dropdown("famsup", "Family Support", ["yes", "no"]),
    FieldSpec.dropdown("paid", "Paid Extra Classes", ["yes", "no"]),
    FieldSpec.dropdown("activities", "Extra Activities", ["yes", "no"]),
    FieldSpec.dropdown("nursery", "Attended Nursery", ["yes", "no"]),
    FieldSpec.dropdown("higher", "Wants Higher Education", ["yes", "no"]),
    FieldSpec.dropdown("internet", "Internet Access", ["yes", "no"]),
    FieldSpec.dropdown("romantic", "In a Relationship", ["yes", "no"]),
    FieldSpec.number("famrel", "Family Relationship Quality", 1, 5),
    FieldSpec.number("freetime", "Free Time", 1, 5),
    FieldSpec.number("goout", "Going Out with Friends", 1, 5),
    FieldSpec.number("Dalc", "Workday Alcohol Use", 1, 5),
    FieldSpec.number("Walc", "Weekend Alcohol Use", 1, 5),
    FieldSpec.number("health", "Health Status", 1, 5),
    FieldSpec.number("absences", "Absences", 0, 93),
    FieldSpec.number("G1", "First Period Grade", 0, 20),
    FieldSpec.number("G2", "Second Period Grade", 0, 20),
  ];

  late final Map<String, TextEditingController> _numberControllers;
  late final Map<String, String?> _dropdownValues;

  bool _loading = false;
  String? _resultText;
  bool _isError = false;

  @override
  void initState() {
    super.initState();
    _numberControllers = {
      for (final f in _fields.where((f) => f.kind == FieldKind.number))
        f.key: TextEditingController(),
    };
    _dropdownValues = {
      for (final f in _fields.where((f) => f.kind == FieldKind.dropdown))
        f.key: null,
    };
  }

  @override
  void dispose() {
    for (final c in _numberControllers.values) {
      c.dispose();
    }
    super.dispose();
  }

  Future<void> _predict() async {
    setState(() {
      _resultText = null;
      _isError = false;
    });

    if (!_formKey.currentState!.validate() ||
        _dropdownValues.values.any((v) => v == null)) {
      setState(() {
        _isError = true;
        _resultText =
            "Please fill in all fields with valid values before predicting.";
      });
      return;
    }

    setState(() => _loading = true);

    final Map<String, dynamic> payload = {};
    for (final f in _fields) {
      if (f.kind == FieldKind.dropdown) {
        payload[f.key] = _dropdownValues[f.key];
      } else {
        payload[f.key] = int.parse(_numberControllers[f.key]!.text.trim());
      }
    }

    try {
      final uri = Uri.parse("$kApiBaseUrl/predict");
      // NOTE: The API is hosted on Render's free tier, which spins down the
      // service after a period of inactivity. The first request after such
      // a "cold start" can take 30-60+ seconds to respond while the server
      // wakes up, so we use a generous timeout to accommodate this.
      final response = await http
          .post(
            uri,
            headers: {"Content-Type": "application/json"},
            body: jsonEncode(payload),
          )
          .timeout(const Duration(seconds: 60));

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        setState(() {
          _isError = false;
          _resultText = "Predicted Final Grade (G3): ${data['predicted_G3']}";
        });
      } else {
        final data = jsonDecode(response.body);
        setState(() {
          _isError = true;
          _resultText =
              "Error (${response.statusCode}): ${data['detail'] ?? response.body}";
        });
      }
    } on TimeoutException {
      setState(() {
        _isError = true;
        _resultText = "The server took too long to respond. If this is the "
            "first request in a while, the API may be waking up from sleep "
            "(free-tier hosting) — please wait a few seconds and tap "
            "Predict again.";
      });
    } catch (e) {
      setState(() {
        _isError = true;
        _resultText = "Network error: could not reach the prediction API.\n$e";
      });
    } finally {
      setState(() => _loading = false);
    }
  }

  Widget _buildField(FieldSpec f) {
    if (f.kind == FieldKind.dropdown) {
      return DropdownButtonFormField<String>(
        initialValue: _dropdownValues[f.key],
        decoration: InputDecoration(
          labelText: f.label,
          border: const OutlineInputBorder(),
          isDense: true,
          contentPadding:
              const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
        ),
        items: f.options
            .map((opt) => DropdownMenuItem(value: opt, child: Text(opt)))
            .toList(),
        onChanged: (value) {
          setState(() => _dropdownValues[f.key] = value);
        },
        validator: (value) => value == null ? "Required" : null,
      );
    } else {
      return TextFormField(
        controller: _numberControllers[f.key],
        keyboardType: TextInputType.number,
        decoration: InputDecoration(
          labelText: f.label,
          hintText: "${f.min}-${f.max}",
          border: const OutlineInputBorder(),
          isDense: true,
          contentPadding:
              const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
        ),
        validator: (value) {
          if (value == null || value.trim().isEmpty) return "Required";
          final n = int.tryParse(value.trim());
          if (n == null) return "Must be a whole number";
          if (n < f.min! || n > f.max!) {
            return "Must be between ${f.min} and ${f.max}";
          }
          return null;
        },
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text("Student Final Grade Predictor"),
        centerTitle: true,
      ),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(16.0),
          child: Form(
            key: _formKey,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                const Text(
                  "Enter the student's details below, then tap Predict "
                  "to estimate their final grade (G3, 0-20).",
                  style: TextStyle(fontSize: 14, color: Colors.black54),
                ),
                const SizedBox(height: 12),
                Expanded(
                  child: ListView.separated(
                    itemCount: _fields.length,
                    separatorBuilder: (_, __) => const SizedBox(height: 10),
                    itemBuilder: (context, index) => _buildField(_fields[index]),
                  ),
                ),
                const SizedBox(height: 12),
                SizedBox(
                  height: 48,
                  child: ElevatedButton(
                    onPressed: _loading ? null : _predict,
                    child: _loading
                        ? const SizedBox(
                            height: 20,
                            width: 20,
                            child: CircularProgressIndicator(strokeWidth: 2),
                          )
                        : const Text("Predict", style: TextStyle(fontSize: 16)),
                  ),
                ),
                const SizedBox(height: 12),
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: _resultText == null
                        ? Colors.grey.shade100
                        : (_isError ? Colors.red.shade50 : Colors.green.shade50),
                    border: Border.all(
                      color: _resultText == null
                          ? Colors.grey.shade300
                          : (_isError ? Colors.red : Colors.green),
                    ),
                    borderRadius: BorderRadius.circular(8),
                  ),
                  child: Text(
                    _resultText ?? "Prediction result will appear here.",
                    style: TextStyle(
                      fontSize: 15,
                      fontWeight: FontWeight.w600,
                      color: _resultText == null
                          ? Colors.black54
                          : (_isError ? Colors.red.shade800 : Colors.green.shade800),
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
