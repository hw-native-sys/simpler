; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__c1a_compress_python_3(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr bfloat, ptr addrspace(6) %0, i64 512
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %66, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %67

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = getelementptr bfloat, ptr addrspace(6) %0, i64 0
  %10 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %11 = call <256 x i1> @llvm.hivm.pset.b32(i32 1)
  %12 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %8, i32 1)
  %13 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %8, i32 1)
  br label %14

14:                                               ; preds = %63, %7
  %15 = phi i64 [ %64, %63 ], [ 0, %7 ]
  %16 = icmp slt i64 %15, %1
  br i1 %16, label %17, label %65

17:                                               ; preds = %14
  %18 = mul i64 %15, 512
  br label %19

19:                                               ; preds = %23, %17
  %20 = phi i16 [ %33, %23 ], [ 0, %17 ]
  %21 = phi <64 x float> [ %32, %23 ], [ %12, %17 ]
  %22 = icmp slt i16 %20, 8
  br i1 %22, label %23, label %34

23:                                               ; preds = %19
  %24 = sext i16 %20 to i64
  %25 = mul i64 %24, 64
  %26 = add i64 %18, %25
  %27 = mul i64 %26, 2
  %28 = getelementptr i8, ptr addrspace(6) %3, i64 %27
  %29 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %28, i32 0, i32 14, i32 0)
  %30 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %29, <256 x i1> %10, i32 0)
  %31 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %30, <64 x float> %30, <256 x i1> %8)
  %32 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %21, <64 x float> %31, <256 x i1> %8)
  %33 = add i16 %20, 1
  br label %19

34:                                               ; preds = %19
  %35 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %21, <256 x i1> %8)
  %36 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %35, float 0x3F60000000000000, <256 x i1> %11)
  %37 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %36, float 0x3EB0C6F7A0000000, <256 x i1> %11)
  %38 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %37, <256 x i1> %11)
  %39 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %13, <64 x float> %38, <256 x i1> %11)
  %40 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %39, <256 x i1> %8, i32 1)
  br label %41

41:                                               ; preds = %45, %34
  %42 = phi i16 [ %62, %45 ], [ 0, %34 ]
  %43 = phi ptr addrspace(6) [ %54, %45 ], [ %9, %34 ]
  %44 = icmp slt i16 %42, 8
  br i1 %44, label %45, label %63

45:                                               ; preds = %41
  %46 = sext i16 %42 to i64
  %47 = mul i64 %46, 64
  %48 = add i64 %18, %47
  %49 = mul i64 %48, 2
  %50 = getelementptr i8, ptr addrspace(6) %3, i64 %49
  %51 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %50, i32 0, i32 14, i32 0)
  %52 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %43, i32 128, i32 14, i32 1)
  %53 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %52, 0
  %54 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %52, 1
  %55 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %51, <256 x i1> %10, i32 0)
  %56 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %53, <256 x i1> %10, i32 0)
  %57 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %55, <64 x float> %40, <256 x i1> %8)
  %58 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %57, <64 x float> %56, <256 x i1> %8)
  %59 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %58, <256 x i1> %8, i32 0, i32 0, i32 0)
  %60 = mul i64 %48, 2
  %61 = getelementptr i8, ptr addrspace(6) %3, i64 %60
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %59, ptr addrspace(6) %61, i32 0, i32 7, i32 0, <256 x i1> %8)
  %62 = add i16 %42, 1
  br label %41

63:                                               ; preds = %41
  %64 = add i64 %15, 1
  br label %14

65:                                               ; preds = %14
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %65
  %66 = add i64 %5, 1
  br label %4, !llvm.loop !1

67:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
