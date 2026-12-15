; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.pnot.z(<256 x i1>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <256 x i8> @llvm.hivm.vldsx1.v256i8(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vcvtii.s82s16.x(<256 x i8>, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16>, <128 x i16>)

declare <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vmul.s.x.v128bf16(<128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_dspark_vector_5(ptr addrspace(6) %0) #0 {
  %2 = getelementptr i16, ptr addrspace(6) %0, i64 49408
  %3 = getelementptr bfloat, ptr addrspace(6) %0, i64 16640
  br label %4

4:                                                ; preds = %aivscope.latch, %1
  %5 = phi i64 [ %76, %aivscope.latch ], [ 0, %1 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %77

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %9 = call <256 x i1> @llvm.hivm.pset.b16(i32 8)
  %10 = call <256 x i1> @llvm.hivm.pset.b16(i32 7)
  %11 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 96)
  %12 = extractvalue { <256 x i1>, i32 } %11, 0
  %13 = extractvalue { <256 x i1>, i32 } %11, 1
  %14 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %2, i32 0, i32 0, i32 0)
  %15 = call <256 x i1> @llvm.hivm.pnot.z(<256 x i1> %10, <256 x i1> %8)
  %16 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 127, <256 x i1> %8, i32 1)
  %17 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 -32768, <256 x i1> %8, i32 1)
  %18 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %9, <256 x i1> %15, <256 x i1> %8)
  %19 = call <256 x i1> @llvm.hivm.pnot.z(<256 x i1> %9, <256 x i1> %8)
  %20 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %12, <256 x i1> %19, <256 x i1> %8)
  %21 = call <256 x i1> @llvm.hivm.pnot.z(<256 x i1> %12, <256 x i1> %8)
  %22 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  br label %23

23:                                               ; preds = %73, %7
  %24 = phi i16 [ %74, %73 ], [ 0, %7 ]
  %25 = icmp slt i16 %24, 32
  br i1 %25, label %26, label %75

26:                                               ; preds = %23
  %27 = sext i16 %24 to i64
  %28 = mul i64 %27, 544
  %29 = mul i64 %27, 272
  %30 = mul i64 %27, 512
  br label %31

31:                                               ; preds = %34, %26
  %32 = phi i16 [ %72, %34 ], [ 0, %26 ]
  %33 = icmp slt i16 %32, 4
  br i1 %33, label %34, label %73

34:                                               ; preds = %31
  %35 = sext i16 %32 to i64
  %36 = mul i64 %35, 128
  %37 = add i64 %28, %36
  %38 = mul i64 %35, 4
  %39 = add i64 %29, %38
  %40 = add i64 %39, 256
  %41 = add i64 %39, 257
  %42 = getelementptr i8, ptr addrspace(6) %0, i64 %37
  %43 = call <256 x i8> @llvm.hivm.vldsx1.v256i8(ptr addrspace(6) %42, i32 0, i32 13, i32 0)
  %44 = add i64 %39, 258
  %45 = mul i64 %40, 2
  %46 = getelementptr i8, ptr addrspace(6) %0, i64 %45
  %47 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %46, i32 0, i32 2, i32 0)
  %48 = mul i64 %41, 2
  %49 = getelementptr i8, ptr addrspace(6) %0, i64 %48
  %50 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %49, i32 0, i32 2, i32 0)
  %51 = add i64 %39, 259
  %52 = mul i64 %44, 2
  %53 = getelementptr i8, ptr addrspace(6) %0, i64 %52
  %54 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %53, i32 0, i32 2, i32 0)
  %55 = mul i64 %51, 2
  %56 = getelementptr i8, ptr addrspace(6) %0, i64 %55
  %57 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %56, i32 0, i32 2, i32 0)
  %58 = add i64 %30, %36
  %59 = call <128 x i16> @llvm.hivm.vcvtii.s82s16.x(<256 x i8> %43, <256 x i1> %22, i32 0)
  %60 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %50, <128 x i16> %47, <256 x i1> %18)
  %61 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %54, <128 x i16> %60, <256 x i1> %20)
  %62 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %59, <128 x i16> %16, <256 x i1> %8)
  %63 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %59, <128 x i16> %17, <256 x i1> %8)
  %64 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %14, <128 x i16> %62)
  %65 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %57, <128 x i16> %61, <256 x i1> %21)
  %66 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %64, <128 x i16> %63, <256 x i1> %8)
  %67 = bitcast <128 x i16> %65 to <128 x bfloat>
  %68 = bitcast <128 x i16> %66 to <128 x bfloat>
  %69 = call <128 x bfloat> @llvm.hivm.vmul.s.x.v128bf16(<128 x bfloat> %68, <128 x bfloat> %67, <256 x i1> %8)
  %70 = mul i64 %58, 2
  %71 = getelementptr i8, ptr addrspace(6) %3, i64 %70
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %69, ptr addrspace(6) %71, i32 0, i32 1, i32 0, <256 x i1> %8)
  %72 = add i16 %32, 1
  br label %31

73:                                               ; preds = %31
  %74 = add i16 %24, 1
  br label %23

75:                                               ; preds = %23
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %75
  %76 = add i64 %5, 1
  br label %4, !llvm.loop !1

77:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
