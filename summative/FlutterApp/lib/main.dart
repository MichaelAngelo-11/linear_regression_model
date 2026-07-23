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
/// IMPORTANT: Update this constant with your deployed Render API base URL,
/// e.g. "https://student-grade-prediction-api.onrender.com"
/// -----------------------------------------------------------------------
const String kApiBaseUrl = "https://YOUR-RENDER-APP.onrender.com";

class FieldSpec {
  final String key;
  final String label;
  final String hint;
  FieldSpec(this.key, this.label, this.hint);
}

class PredictionPage extends StatefulWidget {
  const PredictionPage({super.key});

  @override
  State<PredictionPage> createState() => _PredictionPageState();
}

class _PredictionPageState extends State<PredictionPage> {
  final _formKey = GlobalKey<FormState>();

  // Every field the model needs (matches the FastAPI Pydantic schema)
  final List<FieldSpec> _fields = [
    FieldSpec("school", "School", "GP or MS"),
    FieldSpec("sex", "Sex", "F or M"),
    FieldSpec("age", "Age", "15-22"),
    FieldSpec("address", "Address Type", "U (urban) or R (rural)"),
    FieldSpec("famsize", "Family Size", "LE3 or GT3"),
    FieldSpec("Pstatus", "Parents Status", "T (together) or A (apart)"),
    FieldSpec("Medu", "Mother's Education", "0-4"),
    FieldSpec("Fedu", "Father's Education", "0-4"),
    FieldSpec("Mjob", "Mother's Job", "teacher/health/services/at_home/other"),
    FieldSpec("Fjob", "Father's Job", "teacher/health/services/at_home/other"),
    FieldSpec("reason", "Reason for School", "home/reputation/course/other"),
    FieldSpec("guardian", "Guardian", "mother/father/other"),
    FieldSpec("traveltime", "Travel Time", "1-4"),
    FieldSpec("studytime", "Weekly Study Time", "1-4"),
    FieldSpec("failures", "Past Failures", "0-4"),
    FieldSpec("schoolsup", "Extra School Support", "yes or no"),
    FieldSpec("famsup", "Family Support", "yes or no"),
    FieldSpec("paid", "Paid Extra Classes", "yes or no"),
    FieldSpec("activities", "Extra Activities", "yes or no"),
    FieldSpec("nursery", "Attended Nursery", "yes or no"),
    FieldSpec("higher", "Wants Higher Education", "yes or no"),
    FieldSpec("internet", "Internet Access", "yes or no"),
    FieldSpec("romantic", "In a Relationship", "yes or no"),
    FieldSpec("famrel", "Family Relationship Quality", "1-5"),
    FieldSpec("freetime", "Free Time", "1-5"),
    FieldSpec("goout", "Going Out with Friends", "1-5"),
    FieldSpec("Dalc", "Workday Alcohol Use", "1-5"),
    FieldSpec("Walc", "Weekend Alcohol Use", "1-5"),
    FieldSpec("health", "Health Status", "1-5"),
    FieldSpec("absences", "Absences", "0-93"),
    FieldSpec("G1", "First Period Grade", "0-20"),
    FieldSpec("G2", "Second Period Grade", "0-20"),
  ];

  final Set<String> _numericFields = {
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health",
    "absences", "G1", "G2",
  };

  late final Map<String, TextEditingController> _controllers;

  bool _loading = false;
  String? _resultText;
  bool _isError = false;

  @override
  void initState() {
    super.initState();
    _controllers = {for (final f in _fields) f.key: TextEditingController()};
  }

  @override
  void dispose() {
    for (final c in _controllers.values) {
      c.dispose();
    }
    super.dispose();
  }

  Future<void> _predict() async {
    setState(() {
      _resultText = null;
      _isError = false;
    });

    if (!_formKey.currentState!.validate()) {
      setState(() {
        _isError = true;
        _resultText = "Please fill in all fields with valid values before predicting.";
      });
      return;
    }

    setState(() => _loading = true);

    final Map<String, dynamic> payload = {};
    for (final f in _fields) {
      final raw = _controllers[f.key]!.text.trim();
      if (_numericFields.contains(f.key)) {
        payload[f.key] = int.tryParse(raw) ?? raw;
      } else {
        payload[f.key] = raw;
      }
    }

    try {
      final uri = Uri.parse("$kApiBaseUrl/predict");
      final response = await http
          .post(
            uri,
            headers: {"Content-Type": "application/json"},
            body: jsonEncode(payload),
          )
          .timeout(const Duration(seconds: 20));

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
          _resultText = "Error (${response.statusCode}): ${data['detail'] ?? response.body}";
        });
      }
    } catch (e) {
      setState(() {
        _isError = true;
        _resultText = "Network error: could not reach the prediction API.\n$e";
      });
    } finally {
      setState(() => _loading = false);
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
                    itemBuilder: (context, index) {
                      final f = _fields[index];
                      return TextFormField(
                        controller: _controllers[f.key],
                        keyboardType: _numericFields.contains(f.key)
                            ? TextInputType.number
                            : TextInputType.text,
                        decoration: InputDecoration(
                          labelText: f.label,
                          hintText: f.hint,
                          border: const OutlineInputBorder(),
                          isDense: true,
                          contentPadding:
                              const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
                        ),
                        validator: (value) {
                          if (value == null || value.trim().isEmpty) {
                            return "Required";
                          }
                          return null;
                        },
                      );
                    },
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
